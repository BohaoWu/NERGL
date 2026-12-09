r"""undocumented"""

import torch
from torch import nn
from fastNLP.models.seq2seq_model import Seq2SeqModel
from fastNLP.modules.decoder.seq2seq_decoder import Seq2SeqDecoder
import torch.nn.functional as F
from fastNLP.core.utils import _get_model_device
from functools import partial


class SequenceGeneratorModel(nn.Module):
    """
    Wraps a Seq2SeqModel so that it can generate

    """

    def __init__(self, seq2seq_model: Seq2SeqModel, bos_token_id, eos_token_id=None, max_length=30, max_len_a=0.0,
                 num_beams=1, do_sample=True,
                 repetition_penalty=1, length_penalty=1.0, pad_token_id=0,
                 restricter=None,top_k =1):
        """

        :param Seq2SeqModel seq2seq_model: the sequence-to-sequence model; its decoder generates
        :param int,None bos_token_id: the token id that starts a sequence
        :param int,None eos_token_id: the token id that ends a sequence
        :param int max_length: the maximum length; each sequence is decoded to max_length + max_len_a*src_len
        :param float max_len_a: see max_length. If it is not 0, the State must contain encoder_mask
        :param int num_beams: the beam size
        :param bool do_sample: generate by sampling
        :param float temperature: used only when do_sample is True
        :param int top_k: sample only from the top_k tokens
        :param float top_p: sample only from the top_p tokens (nucleus sampling)
        :param float repetition_penalty: the penalty for repeated tokens
        :param float length_penalty: the length penalty; below 1 favours long sequences, above 1 short ones
        :param int pad_token_id: fills a sequence after it has ended
        """
        super().__init__()
        self.seq2seq_model = seq2seq_model
        self.restricter = restricter
        self.generator = SequenceGenerator(seq2seq_model.decoder, max_length=max_length, max_len_a=max_len_a,
                                           num_beams=num_beams,
                                           do_sample=do_sample,
                                           bos_token_id=bos_token_id,
                                           eos_token_id=eos_token_id,
                                           repetition_penalty=repetition_penalty, length_penalty=length_penalty,
                                           pad_token_id=pad_token_id,
                                           restricter=restricter,
                                           top_k = top_k)

    def forward(self, src_tokens,image_feature, tgt_tokens, rag_tokens, src_seq_len=None, tgt_seq_len=None, rag_seq_len=None, first=None):
        """
        Calls the forward of seq2seq_model

        :param torch.LongTensor src_tokens: bsz x max_len
        :param torch.LongTensor tgt_tokens: bsz x max_len'
        :param torch.LongTensor src_seq_len: bsz
        :param torch.LongTensor tgt_seq_len: bsz
        :return:
        """
        
        return self.seq2seq_model(src_tokens=src_tokens, image_feature=image_feature,tgt_tokens=tgt_tokens, rag_tokens=rag_tokens, src_seq_len=src_seq_len, tgt_seq_len=tgt_seq_len, rag_seq_len=rag_seq_len, first=first)

    def predict(self, src_tokens, image_feature, rag_tokens,src_seq_len=None, rag_seq_len=None, first=None):
        """
        Generates the output for the given source

        :param torch.LongTensor src_tokens: bsz x max_len
        :param torch.LongTensor src_seq_len: bsz
        :return:
        """
        
        img_feat_, state = self.seq2seq_model.prepare_state(src_tokens=src_tokens, rag_tokens=rag_tokens, image_feature=image_feature, src_seq_len=src_seq_len, rag_seq_len=rag_seq_len, first=first)
        result,region_result = self.generator.generate(img_feat_, state)
        return {'pred': result,'region_pred':region_result}


r"""

"""

__all__ = [
    'SequenceGenerator'
]


class SequenceGenerator:
    """
    Decodes sequences with a Seq2SeqDecoder

    """
    def __init__(self, decoder: Seq2SeqDecoder, max_length=20, max_len_a=0.0, num_beams=1,
                 do_sample=False, bos_token_id=None, eos_token_id=None,
                 repetition_penalty=1, length_penalty=1.0, pad_token_id=0, restricter=None,top_k=1):
        """

        :param Seq2SeqDecoder decoder: the decoder
        :param int max_length: the maximum length; each sequence is decoded to max_length + max_len_a*src_len
        :param float max_len_a: see max_length. If it is not 0, the State must contain encoder_mask
        :param int num_beams: the beam size
        :param bool do_sample: generate by sampling
        :param float temperature: used only when do_sample is True
        :param int top_k: sample only from the top_k tokens
        :param float top_p: sample only from the top_p tokens (nucleus sampling)
        :param int,None bos_token_id: the token id that starts a sequence
        :param int,None eos_token_id: the token id that ends a sequence
        :param float repetition_penalty: the penalty for repeated tokens
        :param float length_penalty: the length penalty; below 1 favours long sequences, above 1 short ones
        :param int pad_token_id: fills a sequence after it has ended
        """

        self.generate_func = partial(greedy_generate, decoder=decoder, max_length=max_length, max_len_a=max_len_a,
                                     num_beams=num_beams,
                                     bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                                     repetition_penalty=repetition_penalty,
                                     length_penalty=length_penalty, pad_token_id=pad_token_id,
                                     restricter=restricter,top_k= top_k)
        self.do_sample = do_sample
        self.max_length = max_length
        self.num_beams = num_beams
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.repetition_penalty = repetition_penalty
        self.length_penalty = length_penalty
        self.decoder = decoder
        self.pad_token_id = pad_token_id
        self.restricter = restricter
        self.max_len_a = max_len_a

    @torch.no_grad()
    def generate(self, img_feat_, state, tokens=None):
        """

        :param State state: the State with the encoder output, used by the Decoder
        :param torch.LongTensor,None tokens: batch_size x length, the tokens to start from
        :return: bsz x max_length', the generated tokens. If eos_token_id is not None, every sequence ends with it
        """
        return self.generate_func(img_feat_=img_feat_, tokens=tokens, state=state)


@torch.no_grad()
def greedy_generate(decoder, tokens=None, state=None,img_feat_=None, max_length=20, max_len_a=0.0, num_beams=1,
                    bos_token_id=None, eos_token_id=None, pad_token_id=0,
                    repetition_penalty=1, length_penalty=1.0, restricter=None,top_k = 1):
    """
    Greedy search

    :param Decoder decoder: the decoder
    :param torch.LongTensor tokens: batch_size x len, the decoder input; if None, decoding starts from bos_token_id
    :param State state: holds the encoder outputs
    :param int max_length: the maximum length; each sequence is decoded to max_length + max_len_a*src_len
    :param float max_len_a: see max_length. If it is not 0, the State must contain encoder_mask
    :param int num_beams: the beam size
    :param int bos_token_id: the start token, used when tokens is None
    :param int eos_token_id: the end token; if None, every sequence is decoded to max_length
    :param int pad_token_id: the padding token id
    :param float repetition_penalty: the penalty for repeated tokens
    :param float length_penalty: the length penalty applied to every token except eos
    :return:
    """
    if num_beams == 1:
        token_ids,region_ids = _no_beam_search_generate(decoder, img_feat_= img_feat_, tokens=tokens, state=state, max_length=max_length, max_len_a=max_len_a,
                                             bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                                             repetition_penalty=repetition_penalty, length_penalty=length_penalty,
                                             pad_token_id=pad_token_id, restricter=restricter,top_k=top_k)
    else:
        token_ids = _beam_search_generate(decoder, tokens=tokens, state=state, max_length=max_length, max_len_a=max_len_a,
                                          num_beams=num_beams,
                                          bos_token_id=bos_token_id, eos_token_id=eos_token_id, do_sample=False,
                                          repetition_penalty=repetition_penalty, length_penalty=length_penalty,
                                          pad_token_id=pad_token_id, restricter=restricter)

    return token_ids, region_ids


def _no_beam_search_generate(decoder: Seq2SeqDecoder, state, img_feat_=None,tokens=None, max_length=20, max_len_a=0.0, bos_token_id=None,
                             eos_token_id=None,
                             repetition_penalty=1.0, length_penalty=1.0, pad_token_id=0,
                             restricter=None,top_k = 1):
    device = _get_model_device(decoder)
    region_threshold = 0.0

    if tokens is None:
        if bos_token_id is None:
            raise RuntimeError("You have to specify either `tokens` or `bos_token_id`.")
        batch_size = state.num_samples
        if batch_size is None:
            raise RuntimeError("Cannot infer the number of samples from `state`.")
        tokens = torch.full([batch_size, 1], fill_value=bos_token_id, dtype=torch.long).to(device)
    batch_size = tokens.size(0)
    if state.num_samples:
        assert state.num_samples == batch_size, "The number of samples in `tokens` and `state` should match."

    if eos_token_id is None:
        _eos_token_id = -1
    else:
        _eos_token_id = eos_token_id

    region_ids = torch.full([batch_size, 1, top_k], fill_value=bos_token_id, dtype=torch.long).to(device)

    # decode
    scores, region_scores = decoder.decode(img_feat_= img_feat_, tokens=tokens, state=state) ## return logits
    
    if restricter is not None:
        _, next_tokens = restricter(state, tokens, scores, num_beams=1)
    else:
        next_tokens = scores.argmax(dim=-1, keepdim=True)

    ### a region whose score is below region_threshold (default 0.0) becomes the invalid id region_scores.size(-1)
    region_scores = torch.softmax(region_scores,dim=-1)
    next_region_conf, next_regions = region_scores.topk(k= top_k, dim= -1, largest= True)
    none = torch.full(next_regions.size(), fill_value=region_scores.size(-1), dtype=torch.long).to(device)
    next_regions = torch.where(next_region_conf < region_threshold, none,next_regions)
    
    region_ids = torch.cat([region_ids,next_regions.unsqueeze(1)],dim= 1)


    

    token_ids = torch.cat([tokens, next_tokens], dim=1)
    cur_len = token_ids.size(1)
    dones = token_ids.new_zeros(batch_size).eq(1).__or__(next_tokens.squeeze(1).eq(eos_token_id))
   
    if max_len_a!=0:
        # (bsz x num_beams, )
        if state.encoder_mask is not None:
            max_lengths = (state.encoder_mask.sum(dim=1).float()*max_len_a).long() + max_length
        else:
            max_lengths = tokens.new_full((tokens.size(0), ), fill_value=max_length, dtype=torch.long)
        real_max_length = max_lengths.max().item()
    else:
        real_max_length = max_length
        if state.encoder_mask is not None:
            max_lengths = state.encoder_mask.new_ones(state.encoder_mask.size(0)).long()*max_length
        else:
            max_lengths = tokens.new_full((tokens.size(0),), fill_value=max_length, dtype=torch.long)

    while cur_len < real_max_length:
        scores, region_scores = decoder.decode(img_feat_=img_feat_, tokens=token_ids, state=state)

        if repetition_penalty != 1.0:
            token_scores = scores.gather(dim=1, index=token_ids)
            lt_zero_mask = token_scores.lt(0).float()
            ge_zero_mask = lt_zero_mask.eq(0).float()
            token_scores = lt_zero_mask * repetition_penalty * token_scores + ge_zero_mask / repetition_penalty * token_scores
            scores.scatter_(dim=1, index=token_ids, src=token_scores)  #!!!!!!!!!!!!!!!!!!!!!

        if eos_token_id is not None and length_penalty != 1.0:
            token_scores = scores / cur_len ** length_penalty  # batch_size x vocab_size
            eos_mask = scores.new_ones(scores.size(1))
            eos_mask[eos_token_id] = 0
            eos_mask = eos_mask.unsqueeze(0).eq(1)
            scores = scores.masked_scatter(eos_mask, token_scores)  # every score except that of eos is scaled

        if restricter is not None:
            _, next_tokens = restricter(state, token_ids, scores, 1)
        else:
            next_tokens = scores.argmax(dim=-1, keepdim=True)
        next_tokens = next_tokens.squeeze(-1)

        region_scores = torch.softmax(region_scores,dim=-1)
        next_region_conf, next_regions = region_scores.topk(k= top_k, dim= -1, largest= True)
        none = torch.full(next_regions.size(), fill_value=region_scores.size(-1), dtype=torch.long).to(device)
        next_regions = torch.where(next_region_conf < region_threshold, none,next_regions)
    
        region_ids = torch.cat([region_ids,next_regions.unsqueeze(1)],dim= 1)
        # a sequence that has reached its length is filled with eos
        if _eos_token_id!=-1:
            next_tokens = next_tokens.masked_fill(max_lengths.eq(cur_len+1), _eos_token_id)
        next_tokens = next_tokens.masked_fill(dones, pad_token_id)  # pad the samples that are finished
        tokens = next_tokens.unsqueeze(1)

        
        token_ids = torch.cat([token_ids, tokens], dim=-1)  # batch_size x max_len

       
        end_mask = next_tokens.eq(_eos_token_id)
        dones = dones.__or__(end_mask)
        cur_len += 1

        if dones.min() == 1:
            break

    return token_ids,region_ids


def _beam_search_generate(decoder: Seq2SeqDecoder, tokens=None, state=None, max_length=20, max_len_a=0.0, num_beams=4,
                          bos_token_id=None, eos_token_id=None, do_sample=True,
                          repetition_penalty=1.0, length_penalty=None, pad_token_id=0,
                          restricter=None) -> torch.LongTensor:
    assert do_sample is False
    # beam search
    device = _get_model_device(decoder)
    if tokens is None:
        if bos_token_id is None:
            raise RuntimeError("You have to specify either `tokens` or `bos_token_id`.")
        batch_size = state.num_samples
        if batch_size is None:
            raise RuntimeError("Cannot infer the number of samples from `state`.")
        tokens = torch.full([batch_size, 1], fill_value=bos_token_id, dtype=torch.long).to(device)
    batch_size = tokens.size(0)
    if state.num_samples:
        assert state.num_samples == batch_size, "The number of samples in `tokens` and `state` should match."

    if eos_token_id is None:
        _eos_token_id = -1
    else:
        _eos_token_id = eos_token_id

    scores = decoder.decode(tokens=tokens, state=state)  # pass the length of the whole sequence
    # the sequence may end at the first position
    vocab_size = scores.size(1)
    assert vocab_size >= num_beams, "num_beams should be smaller than the number of vocabulary size."

    scores = F.log_softmax(scores, dim=-1)  # (batch_size, vocab_size)
    # gives (batch_size, num_beams), (batch_size, num_beams)
    # TODO put the length limit here; +1 because the output may be eos
    if restricter is not None:
        _next_scores, _next_tokens = restricter(state, tokens, scores, num_beams+1)
    else:
        # size bsz x (num_beams+1)
        _next_scores, _next_tokens = torch.topk(scores, num_beams+1, dim=1, largest=True, sorted=True)

    # reorder by index
    indices = torch.arange(batch_size, dtype=torch.long).to(device)
    indices = indices.repeat_interleave(num_beams)
    state.reorder_state(indices)
    tokens = tokens.index_select(dim=0, index=indices)  # batch_size * num_beams x length

    if max_len_a!=0:
        # (bsz x num_beams, )
        if state.encoder_mask is not None:
            max_lengths = (state.encoder_mask.sum(dim=1).float()*max_len_a).long() + max_length
        else:
            max_lengths = tokens.new_full((batch_size*num_beams, ), fill_value=max_length, dtype=torch.long)
        real_max_length = max_lengths.max().item()
    else:
        real_max_length = max_length
        if state.encoder_mask is not None:
            max_lengths = state.encoder_mask.new_ones(state.encoder_mask.size(0)).long()*max_length
        else:
            max_lengths = tokens.new_full((batch_size*num_beams,), fill_value=max_length, dtype=torch.long)
    hypos = [
        BeamHypotheses(num_beams, real_max_length, length_penalty, early_stopping=False) for _ in range(batch_size)
    ]

    not_eos_mask = _next_tokens.ne(_eos_token_id)  # True where the token is not eos
    keep_mask = not_eos_mask.cumsum(dim=1).le(num_beams)  # True where the beam is kept
    keep_mask = not_eos_mask.__and__(keep_mask)  # True where the search continues

    next_tokens = _next_tokens.masked_select(keep_mask).view(batch_size, num_beams)  # the tokens that continue
    next_scores = _next_scores.masked_select(keep_mask).view(batch_size, num_beams)

    rows, cols = not_eos_mask.eq(0)[:, :num_beams].nonzero(as_tuple=True)

    if len(rows)>0:  # some sequences ended at the first position
        for row, col in zip(rows.tolist(), cols.tolist()):
            _token = torch.cat([tokens[row*num_beams], _next_tokens[row, col:col+1]], dim=0)
            hypos[row].add(_token.clone(), _next_scores[row, col].item())

    # the generated tokens (batch_size', cur_len)
    token_ids = torch.cat([tokens, next_tokens.view(-1, 1)], dim=-1)
    dones = [False] * batch_size

    beam_scores = next_scores.view(-1)  # batch_size * num_beams

    # the length of the generated tokens
    cur_len = token_ids.size(1)

    # 0, num_beams, 2*num_beams, ...
    batch_inds_with_numbeams_interval = (torch.arange(batch_size) * num_beams).view(-1, 1).to(token_ids)

    while cur_len < real_max_length:
        scores = decoder.decode(token_ids, state)  # (bsz x num_beams, vocab_size)
        if repetition_penalty != 1.0:
            token_scores = scores.gather(dim=1, index=token_ids)
            lt_zero_mask = token_scores.lt(0).float()
            ge_zero_mask = lt_zero_mask.eq(0).float()
            token_scores = lt_zero_mask * repetition_penalty * token_scores + ge_zero_mask / repetition_penalty * token_scores
            scores.scatter_(dim=1, index=token_ids, src=token_scores)

        if _eos_token_id!=-1:
            max_len_eos_mask = max_lengths.eq(cur_len+1)
            eos_scores = scores[:, _eos_token_id]
            # at the maximum length, raise the score of eos
            scores[:, _eos_token_id] = torch.where(max_len_eos_mask, eos_scores+1e32, eos_scores)

        scores = F.log_softmax(scores, dim=-1)  # (batch_size * num_beams, vocab_size)
        _scores = scores + beam_scores[:, None]  # (batch_size * num_beams, vocab_size)
        _scores = _scores.view(batch_size, -1)  # (batch_size, num_beams*vocab_size)
        # TODO put the limit here
        if restricter is not None:
            next_scores, ids = restricter(state, token_ids, _scores, 2 * num_beams)
        else:
            next_scores, ids = torch.topk(_scores, 2 * num_beams, dim=1, largest=True, sorted=True)  # (bsz, 2*num_beams)
        from_which_beam = ids // vocab_size  # (batch_size, 2*num_beams)
        next_tokens = ids % vocab_size  # (batch_size, 2*num_beams)

        # build the next batch:
        # choose which beams stay

        not_eos_mask = next_tokens.ne(_eos_token_id)  # True where the token is not eos
        keep_mask = not_eos_mask.cumsum(dim=1).le(num_beams)  # True where the beam is kept
        keep_mask = not_eos_mask.__and__(keep_mask)  # True where the search continues

        _next_tokens = next_tokens.masked_select(keep_mask).view(-1, 1)
        _from_which_beam = from_which_beam.masked_select(keep_mask).view(batch_size, num_beams)  # the beam each token comes from
        _next_scores = next_scores.masked_select(keep_mask).view(batch_size, num_beams)
        beam_scores = _next_scores.view(-1)

        flag = True
        if cur_len+1 == real_max_length:
            eos_batch_idx = torch.arange(batch_size).to(next_tokens).repeat_interleave(repeats=num_beams, dim=0)
            eos_beam_ind = torch.arange(num_beams).to(token_ids).repeat(batch_size)  # the index
            eos_beam_idx = from_which_beam[:, :num_beams].reshape(-1)  # the beam it comes from
        else:
            # add the sequences of each batch within num_beams to the finished ones; True where a sequence ends
            effective_eos_mask = next_tokens[:, :num_beams].eq(_eos_token_id)  # batch_size x num_beams
            if effective_eos_mask.sum().gt(0):
                eos_batch_idx, eos_beam_ind = effective_eos_mask.nonzero(as_tuple=True)
                # from_which_beam is (batch_size, 2*num_beams), hence 2*num_beams
                eos_beam_idx = eos_batch_idx * num_beams * 2 + eos_beam_ind
                eos_beam_idx = from_which_beam.view(-1)[eos_beam_idx]  # the beam each eos really comes from
            else:
                flag = False

        if flag:
            _token_ids = torch.cat([token_ids, _next_tokens], dim=-1)
            for batch_idx, beam_ind, beam_idx in zip(eos_batch_idx.tolist(), eos_beam_ind.tolist(),
                                                     eos_beam_idx.tolist()):
                if not dones[batch_idx]:
                    score = next_scores[batch_idx, beam_ind].item()
                    # then append an eos at the end
                    if _eos_token_id!=-1:
                        hypos[batch_idx].add(_token_ids[batch_idx * num_beams + beam_idx, :cur_len].clone(), score)
                    else:
                        hypos[batch_idx].add(_token_ids[batch_idx * num_beams + beam_idx].clone(), score)

        # update the state and reorder token_ids
        reorder_inds = (batch_inds_with_numbeams_interval + _from_which_beam).view(-1)  # flatten to one dimension
        state.reorder_state(reorder_inds)
        # reorder token_ids
        token_ids = torch.cat([token_ids.index_select(index=reorder_inds, dim=0), _next_tokens], dim=-1)

        for batch_idx in range(batch_size):
            dones[batch_idx] = dones[batch_idx] or hypos[batch_idx].is_done(next_scores[batch_idx, 0].item()) or \
                               max_lengths[batch_idx*num_beams]==cur_len+1

        cur_len += 1

        if all(dones):
            break

    # select the best hypotheses
    tgt_len = token_ids.new_zeros(batch_size)
    best = []

    for i, hypotheses in enumerate(hypos):
        best_hyp = max(hypotheses.hyp, key=lambda x: x[0])[1]
        # turn the tokens replaced above back into eos
        if _eos_token_id!=-1:
            best_hyp = torch.cat([best_hyp, best_hyp.new_ones(1)*_eos_token_id])
        tgt_len[i] = len(best_hyp)
        best.append(best_hyp)

    # generate target batch
    decoded = token_ids.new_zeros(batch_size, tgt_len.max().item()).fill_(pad_token_id)
    for i, hypo in enumerate(best):
        decoded[i, :tgt_len[i]] = hypo

    return decoded


class BeamHypotheses(object):
    def __init__(self, num_beams, max_length, length_penalty, early_stopping):
        """
        Initialize n-best list of hypotheses.
        """
        self.max_length = max_length - 1  # ignoring bos_token
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.hyp = []
        self.worst_score = 1e9

    def __len__(self):
        """
        Number of hypotheses in the list.
        """
        return len(self.hyp)

    def add(self, hyp, sum_logprobs):
        """
        Add a new hypothesis to the list.
        """
        score = sum_logprobs / len(hyp) ** self.length_penalty
        if len(self) < self.num_beams or score > self.worst_score:
            self.hyp.append((score, hyp))
            if len(self) > self.num_beams:
                sorted_scores = sorted([(s, idx) for idx, (s, _) in enumerate(self.hyp)])
                del self.hyp[sorted_scores[0][1]]
                self.worst_score = sorted_scores[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs):
        """
        If there are enough hypotheses and that none of the hypotheses being generated
        can become better than the worst one in the heap, then we are done with this sentence.
        """
        if len(self) < self.num_beams:
            return False
        elif self.early_stopping:
            return True
        else:
            return self.worst_score >= best_sum_logprobs / self.max_length ** self.length_penalty


