import torch
from .modeling_bart_multi_concat import BartEncoder, BartDecoder, BartModel
from transformers import AutoTokenizer
from fastNLP import seq_len_to_mask
from fastNLP.modules import Seq2SeqEncoder, Seq2SeqDecoder, State
import torch.nn.functional as F
from fastNLP.models import Seq2SeqModel
from torch import nn

import data_processing.config as config



def mask_iamge(image_feature):
    """True for the candidate regions of a print, False for the padding rows.

    data_pipe fills the rows after the last candidate region with zeros, so a region is real when its
    row is not all zero. The sign of the feature sum is no test: the features of Grounding DINO and
    many of CLIP sum below zero."""
    return image_feature.ne(0).any(dim=-1)


def pack_rag_title(rag_tokens, rag_seq_len, src_tokens, src_seq_len, pad_token_id):
    """[LLM output; title] for each print, with the padding after both.

    The two fields come padded to their own batch maximum. Concatenating them as they are would put
    padding between the LLM output and the title, so the position of every title token, and its position
    embedding, would depend on the longest LLM output in the batch. Here the title of print i starts at
    position rag_seq_len[i]. Returns the tokens and the mask of the real positions."""
    bsz = src_tokens.size(0)
    total = rag_seq_len + src_seq_len
    pos = torch.arange(int(total.max()), device=src_tokens.device).unsqueeze(0).expand(bsz, -1)
    r = rag_seq_len.unsqueeze(1)
    in_rag = pos < r
    in_src = (pos >= r) & (pos < total.unsqueeze(1))
    rag_part = rag_tokens.gather(1, pos.clamp(max=rag_tokens.size(1) - 1))
    src_part = src_tokens.gather(1, (pos - r).clamp(min=0, max=src_tokens.size(1) - 1))
    tokens = torch.where(in_rag, rag_part, torch.where(in_src, src_part, torch.full_like(pos, pad_token_id)))
    return tokens, in_rag | in_src


class FBartEncoder(Seq2SeqEncoder):
    def __init__(self, encoder, pad_token_id):
        super().__init__()
        assert isinstance(encoder, BartEncoder)
        self.bart_encoder = encoder
        self.pad_token_id = pad_token_id   # fills the positions after [LLM; title]; they are masked

    def forward(self, src_tokens, image_feature, rag_tokens, src_seq_len, rag_seq_len):
        if config.switch_rag:
            # the LLM output, then the title, then the padding (pack_rag_title)
            input_tokens, mask = pack_rag_title(rag_tokens, rag_seq_len, src_tokens, src_seq_len, self.pad_token_id)
        else:
            mask = seq_len_to_mask(src_seq_len, max_len=src_tokens.size(1))
            input_tokens = src_tokens

        image_mask = mask_iamge(image_feature)
        img_feat_, dict = self.bart_encoder(
            input_ids=input_tokens,
            image_feature=image_feature,
            attention_mask=mask,
            image_mask = image_mask,
            return_dict=True,
            output_hidden_states=True
        )  # last_hidden_state: tensor(bsz, max_len, 768),  hidden_states: tuple((baz, max_len, 768)),  attentions
        encoder_outputs = dict.last_hidden_state
        hidden_states = dict.hidden_states
        multi_modal_mask = torch.cat((image_mask,mask),dim=-1)
        return img_feat_, encoder_outputs, multi_modal_mask, hidden_states


class FBartDecoder(Seq2SeqDecoder):
    def __init__(self, decoder, pad_token_id, label_ids, use_encoder_mlp=True):
        super().__init__()
        assert isinstance(decoder, BartDecoder)
        self.decoder = decoder
        causal_mask = torch.zeros(512, 512).fill_(float('-inf'))
        causal_mask = causal_mask.triu(diagonal=1)
        self.register_buffer('causal_masks', causal_mask.float())
        self.pad_token_id = pad_token_id
        self.label_start_id = min(label_ids)
        self.label_end_id = max(label_ids)+1
        mapping = torch.LongTensor([0, 2]+label_ids)
        self.register_buffer('mapping', mapping)
        self.src_start_index = len(mapping)  # target ids from here on point into the source
        hidden_size = decoder.embed_tokens.weight.size(1)
        if use_encoder_mlp:
            self.encoder_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size),
                                             nn.Dropout(0.3),
                                             nn.ReLU(),
                                             nn.Linear(hidden_size, hidden_size))

    def forward(self, tokens, state):
        encoder_outputs = state.encoder_output
        encoder_pad_mask = state.encoder_mask

        first = state.first

        # after the tokens everything is padding, because 1 is eos (set in the pipe)
        cumsum = tokens.eq(1).flip(dims=[1]).cumsum(dim=-1)
        tgt_pad_mask = cumsum.flip(dims=[1]).ne(cumsum[:, -1:])

        # map the target ids to decoder input ids
        mapping_token_mask = tokens.lt(self.src_start_index)  # True where the id is taken from the mapping (a special token or a tag)
        
        mapped_tokens = tokens.masked_fill(tokens.ge(self.src_start_index), 0)
        tag_mapped_tokens = self.mapping[mapped_tokens]

        src_tokens_index = tokens - self.src_start_index # bsz x num_src_token
        src_tokens_index = src_tokens_index.masked_fill(src_tokens_index.lt(0), 0)
        src_tokens = state.src_tokens
        if first is not None:
            src_tokens = src_tokens.gather(index=first, dim=1)
        word_mapped_tokens = src_tokens.gather(index=src_tokens_index, dim=1)

        tokens = torch.where(mapping_token_mask, tag_mapped_tokens, word_mapped_tokens)
        tokens = tokens.masked_fill(tgt_pad_mask, self.pad_token_id)

        if self.training:
            tokens = tokens[:, :-1]
            decoder_pad_mask = tokens.eq(self.pad_token_id)  # True at the padding positions
            dict = self.decoder(input_ids=tokens,
                                encoder_hidden_states=encoder_outputs,
                                encoder_padding_mask=encoder_pad_mask,
                                decoder_padding_mask=decoder_pad_mask,
                                decoder_causal_mask=self.causal_masks[:tokens.size(1), :tokens.size(1)],
                                return_dict=True)
        else:
            past_key_values = state.past_key_values
            dict = self.decoder(input_ids=tokens,
                                encoder_hidden_states=encoder_outputs,
                                encoder_padding_mask=encoder_pad_mask,
                                decoder_padding_mask=None,
                                decoder_causal_mask=None,
                                past_key_values=past_key_values,
                                use_cache=True,
                                return_dict=True)
        hidden_state = dict.last_hidden_state  # bsz x max_len x hidden_size
        # one dropout fewer than CaGFBartDecoder
        if not self.training:
            state.past_key_values = dict.past_key_values

        logits = hidden_state.new_full((hidden_state.size(0), hidden_state.size(1), self.src_start_index+src_tokens.size(-1)),
                                       fill_value=-1e24)


        eos_scores = F.linear(hidden_state, self.decoder.embed_tokens.weight[2:3])  # bsz x max_len x 1
        tag_scores = F.linear(hidden_state, self.decoder.embed_tokens.weight[self.label_start_id:self.label_end_id])  # bsz x max_len x num_class

        # bsz x max_word_len x hidden_size
        src_outputs = state.encoder_output

        if hasattr(self, 'encoder_mlp'):
            src_outputs = self.encoder_mlp(src_outputs)

        if first is not None:
            mask = first.eq(0)  # padding, read off the unshifted index
            # The encoder is fed the knowledge stream of each print followed by its title
            # (pack_rag_title), so a title position sits rag_seq_len places further along
            # the encoder output. state.src_tokens above holds the title alone and is indexed
            # directly, which is why only this gather needs the shift.
            gather_at = first
            if config.switch_rag and state.rag_tokens is not None:
                gather_at = first + state.rag_seq_len.unsqueeze(1)
            src_outputs = src_outputs.gather(
                index=gather_at.unsqueeze(2).repeat(1, 1, src_outputs.size(-1)), dim=1)
        else:
            mask = state.encoder_mask.eq(0)

        mask = mask.unsqueeze(1).__or__(src_tokens.eq(2).cumsum(dim=1).ge(1).unsqueeze(1))
        # unlike CaGFBartDecoder, only the encoder and decoder outputs are used; CaGFBartDecoder averages the input embeddings with the encoder outputs
        word_scores = torch.einsum('blh,bnh->bln', hidden_state, src_outputs)  # bsz x max_len x max_word_len
        word_scores = word_scores.masked_fill(mask, -1e32)

        logits[:, :, 1:2] = eos_scores
        logits[:, :, 2:self.src_start_index] = tag_scores
        logits[:, :, self.src_start_index:] = word_scores

        return logits

    def decode(self,img_feat_,  tokens, state):
        return self(img_feat_, tokens, state)


class CaGFBartDecoder(FBartDecoder):
    def __init__(self, decoder, pad_token_id, label_ids, avg_feature=True, use_encoder_mlp=False,box_num = 36):
        super().__init__(decoder, pad_token_id, label_ids, use_encoder_mlp=use_encoder_mlp)
        self.avg_feature = avg_feature  # avg_feature: average each token embedding with its encoder output
        self.dropout_layer = nn.Dropout(0.3)
        self.box_num = box_num
        hidden_size = decoder.embed_tokens.weight.size(1)
        self.region_select = nn.Sequential(nn.Linear(hidden_size, hidden_size),
                                             nn.Dropout(0.3),
                                             nn.ReLU(),
                                             nn.Linear(hidden_size,self.box_num))

    def forward(self, img_feat_, tokens, state):  
        
        bsz, max_len = tokens.size()
        encoder_outputs = state.encoder_output  
        encoder_pad_mask = state.encoder_mask 
        
        first = state.first  # word-start index inside the title, 0 at the padding
        target = tokens
        
        ## tokens to tokenize-id
        # mask target
        cumsum = tokens.eq(1).flip(dims=[1]).cumsum(dim=-1)  
        tgt_pad_mask = cumsum.flip(dims=[1]).ne(cumsum[:, -1:]) 
        # map the target (the input of the decoder) to the embedding ids of the encoder
        mapping_token_mask = tokens.lt(self.src_start_index)  
        # map the tags
        mapped_tokens = tokens.masked_fill(tokens.ge(self.src_start_index), 0)  
        tag_mapped_tokens = self.mapping[mapped_tokens]    # special tokens and tags
        # map the word positions
        src_tokens_index = tokens - self.src_start_index  # position in the source: the word ids start after the tags
        src_tokens_index = src_tokens_index.masked_fill(src_tokens_index.lt(0), 0)  # 0 where the id is not a word position
        src_tokens = state.src_tokens  
        if first is not None:
            src_tokens = src_tokens.gather(index=first, dim=1)  # the title positions as they are, the padding takes position 0
        word_mapped_tokens = src_tokens.gather(index=src_tokens_index, dim=1) 
        # combine the two mappings
        tokens = torch.where(mapping_token_mask, tag_mapped_tokens, word_mapped_tokens)  
        tokens = tokens.masked_fill(tgt_pad_mask, self.pad_token_id)  
        #### the input_ids of the decoder: the target, written as positions and tags, converted to token ids of the encoder
        
        if self.training:
            tokens = tokens[:, :-1]  
            decoder_pad_mask = tokens.eq(self.pad_token_id)  # True at the padding positions
            
            dict = self.decoder(input_ids=tokens,
                                encoder_hidden_states=encoder_outputs,  # (bsz, max_len, 768)
                                encoder_padding_mask=encoder_pad_mask,  
                                decoder_padding_mask=decoder_pad_mask,  # (bsz, max_target-1)
                                decoder_causal_mask=self.causal_masks[:tokens.size(1), :tokens.size(1)], 
                                return_dict=True)  # BaseModelOutputWithPast: last_hidden_state, past_key_values, hidden_states, attentions
        else:
            past_key_values = state.past_key_values
            dict = self.decoder(input_ids=tokens,
                                encoder_hidden_states=encoder_outputs,
                                encoder_padding_mask=encoder_pad_mask,
                                decoder_padding_mask=None,
                                decoder_causal_mask=None,
                                past_key_values=past_key_values,
                                use_cache=True,
                                return_dict=True)
        hidden_state = dict.last_hidden_state  # bsz x target_len x hidden_size
        hidden_state = self.dropout_layer(hidden_state)
        if not self.training:
            state.past_key_values = dict.past_key_values

        logits = hidden_state.new_full((hidden_state.size(0), hidden_state.size(1), self.src_start_index+src_tokens.size(-1)), fill_value=-1e24)   # (bsz, max_target, number of special tokens and tags + max_len)
        
        
        eos_scores = F.linear(hidden_state, self.dropout_layer(self.decoder.embed_tokens.weight[2:3]))  # (bsz, max_target, 768) x (768 ,1) -> (bsz, max_target, 1)
        tag_scores = F.linear(hidden_state, self.dropout_layer(self.decoder.embed_tokens.weight[self.label_start_id:self.label_end_id]))  # bsz x max_len x num_class                                                                 
        

       
        src_outputs = state.encoder_output[:,self.box_num:,:]  
        src_img_outputs = state.encoder_output[:,:self.box_num,:]

        if hasattr(self, 'encoder_mlp'):
            src_outputs = self.encoder_mlp(src_outputs)
            src_img_outputs = self.encoder_mlp(src_img_outputs)

        if first is not None:
            mask = first.eq(0)  # padding, read off the unshifted index
            # The encoder is fed the knowledge stream of each print followed by its title
            # (pack_rag_title), so a title position sits rag_seq_len places further along
            # the encoder output. state.src_tokens above holds the title alone and is indexed
            # directly, which is why only this gather needs the shift.
            gather_at = first
            if config.switch_rag and state.rag_tokens is not None:
                gather_at = first + state.rag_seq_len.unsqueeze(1)
            src_outputs = src_outputs.gather(
                index=gather_at.unsqueeze(2).repeat(1, 1, src_outputs.size(-1)), dim=1)
        else:
            raise ValueError("CaGFBartDecoder: first is None; the decoder needs the word-start index of the title")
        mask = mask.unsqueeze(1)

        input_embed = self.dropout_layer(self.decoder.embed_tokens(src_tokens))  # bsz x max_word_len x hidden_size
        input_img_embed = self.dropout_layer(img_feat_)  # bsz, box_num, hidden_size

        if self.avg_feature:  # merge the features first
            src_outputs = (src_outputs + input_embed)/2   
            src_img_outputs = (src_img_outputs + input_img_embed) /2
        word_scores = torch.einsum('blh,bnh->bln', hidden_state, src_outputs) 
        img_scores = torch.einsum('blh,bnh->bln', hidden_state, src_img_outputs)
        if not self.avg_feature:
            gen_scores = torch.einsum('blh,bnh->bln', hidden_state, input_embed)  
            word_scores = (gen_scores + word_scores)/2
            gen_img_scores = torch.einsum('blh,bnh->bln', hidden_state, input_img_embed)  
            img_scores = (gen_img_scores + img_scores)/2
        
        mask = mask.__or__(src_tokens.eq(2).cumsum(dim=1).ge(1).unsqueeze(1))  # 2 is the end token
        word_scores = word_scores.masked_fill(mask, -1e32)  

        logits[:, :, 1:2] = eos_scores
        logits[:, :, 2:self.src_start_index] = tag_scores
        logits[:, :, self.src_start_index:] = word_scores   # logits: (bsz, target, number of tags + max_len)
       
        if self.training:

            region_ind = target[:,:-1].eq(2)   ## bsz, max_len
            img_logits = img_scores[region_ind]  ## ??, box_num
            return logits, img_logits   ## logits:(bsz, target_len, n_class+max_len)  region_pred:(bsz, ??, max_box+1 )
        else:  
            
            logits = logits[:,-1,:] ## logits:(bsz, n_class+max_len)
            img_logits = img_scores[:,-1,:]
            return logits, img_logits





class BartSeq2SeqModel(Seq2SeqModel):
    @classmethod  
    def build_model(cls, bart_model, tokenizer, label_ids, decoder_type=None,
                    use_encoder_mlp=False,box_num = 36):
        model = BartModel.from_pretrained(bart_model)
        num_tokens, _ = model.encoder.embed_tokens.weight.shape
        model.resize_token_embeddings(len(tokenizer))   # extend the vocabulary
        encoder = model.encoder
        decoder = model.decoder

        # put the tags (e.g. "<<person>>") before the original vocabulary of the decoder; each is embedded with the embedding of its tag name
        _tokenizer = AutoTokenizer.from_pretrained(bart_model)
        added_tokens = list(tokenizer.added_tokens_encoder.keys()) if hasattr(tokenizer, 'added_tokens_encoder') else getattr(tokenizer, 'unique_no_split_tokens', [])
        for token in added_tokens:
            if token == '<<uncovered region>>':
                # UNCOVERED_TAG=1: starts below as a copy of <<no region>>, the label it replaces
                continue
            if token[:2] == '<<':  # special token
                # check index
                index = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(token))
                if len(index)>1:
                    raise RuntimeError(f"{token} wrong split")   
                else:
                    index = index[0]
                assert index>=num_tokens, (index, num_tokens, token) 
                # indexs is tokenized type of NE, and transform it into tokens of subword
                indexes = _tokenizer.convert_tokens_to_ids(_tokenizer.tokenize(token[2:-2])) 
                # a copy: the row is a view, and the lines below would otherwise write into the pretrained
                # embedding of the first sub-word of the name (for the region tags, the bare '▁' of the titles)
                embed = model.encoder.embed_tokens.weight.data[indexes[0]].clone()
                for i in indexes[1:]:
                    embed += model.decoder.embed_tokens.weight.data[i]
                embed /= len(indexes)   
                # embed is an normilizated vector, which is the
                model.decoder.embed_tokens.weight.data[index] = embed
        if '<<uncovered region>>' in added_tokens:
            # the tag that replaces <<no region>> for depicted entities without a covering candidate
            # starts from the embedding of <<no region>>
            new_id = tokenizer.convert_tokens_to_ids('<<uncovered region>>')
            old_id = tokenizer.convert_tokens_to_ids('<<no region>>')
            model.decoder.embed_tokens.weight.data[new_id] = model.decoder.embed_tokens.weight.data[old_id].clone()

        encoder = FBartEncoder(encoder, pad_token_id=tokenizer.pad_token_id)
        if decoder_type is None:
            decoder = FBartDecoder(decoder, pad_token_id=tokenizer.pad_token_id, label_ids=label_ids, box_num =box_num)  # label_ids: the ids of the tags (e.g. "<<actor>>") in the tokenizer, after the original vocabulary
        elif decoder_type == 'avg_score':
            decoder = CaGFBartDecoder(decoder, pad_token_id=tokenizer.pad_token_id, label_ids=label_ids,
                                      avg_feature=False, use_encoder_mlp=use_encoder_mlp,box_num =box_num)
        elif decoder_type == 'avg_feature':
            decoder = CaGFBartDecoder(decoder, pad_token_id=tokenizer.pad_token_id, label_ids=label_ids,
                                      avg_feature=True, use_encoder_mlp=use_encoder_mlp,box_num =box_num)
        else:
            raise RuntimeError("Unsupported feature.")

        return cls(encoder=encoder, decoder=decoder)

    def prepare_state(self, src_tokens, image_feature,rag_tokens,src_seq_len=None, first=None, tgt_seq_len=None, rag_seq_len=None):
        img_feat_, encoder_outputs, encoder_mask, hidden_states = self.encoder(src_tokens,image_feature,rag_tokens, src_seq_len, rag_seq_len)
        src_embed_outputs = hidden_states[0]
        state = BartState(encoder_outputs, encoder_mask, src_tokens, rag_tokens, first, src_embed_outputs,
                          rag_seq_len=rag_seq_len)
        # BartState holds: src_tokens, rag_tokens, first, src_embed_outputs, rag_seq_len
        return img_feat_, state

    def forward(self, src_tokens,image_feature, tgt_tokens, rag_tokens, src_seq_len, tgt_seq_len, rag_seq_len, first):
        """

        :param torch.LongTensor src_tokens: the source tokens
        :param torch.LongTensor tgt_tokens: the target tokens
        :param torch.LongTensor first: the first bpe of each word, bsz x max_word_len
        :param torch.LongTensor src_seq_len: the source length
        :param torch.LongTensor tgt_seq_len: the target length, not used by default
        :return: {'pred': torch.Tensor}, where pred is bsz x max_len x vocab_size
        """
        
        img_feat_, state = self.prepare_state(src_tokens, image_feature,rag_tokens,src_seq_len, first, tgt_seq_len, rag_seq_len=rag_seq_len)
        decoder_output, region_pred = self.decoder(img_feat_, tgt_tokens, state)  # (bsz, max_target, max_len + number of tags): one score per target token and class
        if isinstance(decoder_output, torch.Tensor):
            return {'pred': decoder_output,'region_pred':region_pred}
        else:
            raise TypeError(f"Unsupported return type from Decoder:{type(self.decoder)}")



class BartState(State):
    def __init__(self, encoder_output, encoder_mask, src_tokens, rag_tokens, first, src_embed_outputs, rag_seq_len=None):
        super().__init__(encoder_output, encoder_mask)
        self.past_key_values = None
        self.src_tokens = src_tokens
        self.rag_tokens = rag_tokens
        self.rag_seq_len = rag_seq_len   # where the title of each print starts in the encoder input
        self.first = first
        self.src_embed_outputs = src_embed_outputs

    def reorder_state(self, indices: torch.LongTensor):
        super().reorder_state(indices)
        self.src_tokens = self._reorder_state(self.src_tokens, indices)
        self.rag_tokens = self._reorder_state(self.rag_tokens, indices)
        if self.rag_seq_len is not None:
            self.rag_seq_len = self._reorder_state(self.rag_seq_len, indices)
        if self.first is not None:
            self.first = self._reorder_state(self.first, indices)
        self.src_embed_outputs = self._reorder_state(self.src_embed_outputs, indices)
        if self.past_key_values is not None:
            new = []
            for layer in self.past_key_values:
                new_layer = {}
                for key1 in list(layer.keys()):
                    new_layer_ = {}
                    for key2 in list(layer[key1].keys()):
                        if layer[key1][key2] is not None:
                            layer[key1][key2] = self._reorder_state(layer[key1][key2], indices)
                        new_layer_[key2] = layer[key1][key2]
                    new_layer[key1] = new_layer_
                new.append(new_layer)
            self.past_key_values = new