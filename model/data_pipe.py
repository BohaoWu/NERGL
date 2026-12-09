import re
from fastNLP.io import ConllLoader
from fastNLP.io.pipe.utils import iob2
from fastNLP import DataSet, Instance
from fastNLP.io import Pipe
from transformers import AutoTokenizer
from fastNLP.core.metrics import _bio_tag_to_spans
from fastNLP.io import DataBundle
from fastNLP.core.field import Padder

class IdentityPadder(Padder):
    """Returns the batch as a plain list without any padding."""
    def __call__(self, contents, field_name, field_ele_dtype, dim):
        return contents

class RegionLabelPadder(Padder):
    """Pads a list-of-list-of-arrays to a 3D tensor (batch, max_entities, feat_dim)."""
    def __call__(self, contents, field_name, field_ele_dtype, dim):
        import torch
        max_ents = max(len(c) for c in contents)
        feat_dim = contents[0][0].shape[0]
        batch = torch.zeros(len(contents), max_ents, feat_dim)
        for i, sample in enumerate(contents):
            for j, arr in enumerate(sample):
                batch[i, j] = torch.tensor(arr, dtype=torch.float)
        return batch

class CoverFlagPadder(Padder):
    """Pads a list-of-list-of-scalar-arrays to a 2D tensor (batch, max_entities)."""
    def __call__(self, contents, field_name, field_ele_dtype, dim):
        import torch
        max_ents = max(len(c) for c in contents)
        batch = torch.full((len(contents), max_ents), fill_value=-1, dtype=torch.long)
        for i, sample in enumerate(contents):
            for j, arr in enumerate(sample):
                batch[i, j] = int(arr[0])
        return batch
import numpy as np
from itertools import chain
import os
import torch
import torchvision

import data_processing.config as config
import data_processing.gpt_request as gpt_request
from model import title_seg


class BartNERPipe(Pipe):
    def __init__(self,image_feature_path=None, 
                      image_annotation_path= None,
                      max_bbox =16,
                      normalize=False,
                      tokenizer='facebook/bart-base', 
                      target_type='word'):
        """

        :param tokenizer:
        :param dataset_name:
        :param target_type:
            word: generate the start of each word (the only type supported)
            bpe: generate every bpe
            span: generate the start and the end of each span
            span_bpe: generate every bpe of the start and of the end of each span
        """
        super().__init__()
        
        
        self.image_feature_path=image_feature_path  # VinVL features
        self.image_annotation_path = image_annotation_path
        
        self.max_bbox= max_bbox  
        self.max_aspect = 6
        self.region_dim=2048
        self.normalize = normalize

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        
        assert target_type in ('word') #

        cur_num_tokens = self.tokenizer.vocab_size
        self.num_token_in_orig_tokenizer = cur_num_tokens
        self.target_type = target_type
        self.gpt_client = gpt_request.GPTClient()
        self.gpt_path = config.rag_gpt_file
        self.gpt_dict_path = config.rag_gpt_dict_file
        self.raw_file_path = config.raw_file
        
        self.not_cover = 0
        self.covered = 0

    def get_rag_dict_from_file(self):
        rag_dict = {}
        with open(self.gpt_dict_path, "r") as f:
            for i in f.readlines():
                line = i.split("###")
                try:
                    rag_dict[line[0]] = line[1].replace("\n","")
                except Exception as e:
                    print(line)
                    
        return rag_dict

    def add_tags_to_special_tokens(self, data_bundle):
        
        mapping ={}
         
        ## targt-region relation
        mapping['0'] ='<<which region>>'  ## from the last item of region_label: 0 if the entity has a region, 1 if not
        mapping['1'] ='<<no region>>'
        
        
        ### New Entity Type
        new_entity_type_1 = '<<地名>>'
        new_entity_type_2 = '<<役者>>'
        new_entity_type_3 = '<<替名>>'
        new_entity_type_4 = '<<演目>>'
        mapping['地名'] = new_entity_type_1
        mapping['役者'] = new_entity_type_2
        mapping['替名'] = new_entity_type_3
        mapping['演目'] = new_entity_type_4
        if config.uncovered_tag:
            # placed after the types, so that the ids of the other tags do not change
            mapping['2'] = '<<uncovered region>>'
        self.mapping = mapping
        

        sorted_add_tokens = list(mapping.values())
        for tok in sorted_add_tokens:
            assert self.tokenizer.convert_tokens_to_ids([tok])[0] == self.tokenizer.unk_token_id
        if hasattr(self.tokenizer, 'unique_no_split_tokens'):
            self.tokenizer.unique_no_split_tokens = self.tokenizer.unique_no_split_tokens + sorted_add_tokens
        self.tokenizer.add_tokens(sorted_add_tokens)
        self.mapping2id = {}  # tag after conversion -> its id in the tokenizer, used to initialise the embedding
        self.mapping2targetid = {}  # original tag -> its target id

        for key, value in self.mapping.items():
            key_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize(value))
            assert len(key_id) == 1, value
            assert key_id[0] >= self.num_token_in_orig_tokenizer
            self.mapping2id[value] = key_id[0]  
            self.mapping2targetid[key] = len(self.mapping2targetid)

    def read_image_label(self,img_id):
        import xml.etree.ElementTree as ET
        fn=os.path.join(self.image_annotation_path,img_id+'.xml')
        tree=ET.parse(fn)
        root=tree.getroot()
        aspects = []
        boxes = []
        for object_container in root.findall('object'):
            for names in object_container.findall('name'):
                box_name=names.text
                box_container = object_container.findall('bndbox')
                if len(box_container) > 0:
                    xmin = int(box_container[0].findall('xmin')[0].text) 
                    ymin = int(box_container[0].findall('ymin')[0].text) 
                    xmax = int(box_container[0].findall('xmax')[0].text) 
                    ymax = int(box_container[0].findall('ymax')[0].text) 
                aspects.append(box_name)
                boxes.append([xmin,ymin,xmax,ymax])
        return aspects, boxes

    def get_tokens_from_words(self, words):
        # get tokens from words
        word_bpes = [[self.tokenizer.bos_token_id]]
        first = []  # index of the first bpe of each word
        cur_bpe_len = 1
        for word in words:
            bpes = title_seg.unit_bpes(word, self.tokenizer)   # tokenize + ids for a character
            first.append(cur_bpe_len)
            cur_bpe_len += len(bpes)
            word_bpes.append(bpes)
        assert first[-1] + len(bpes) == sum(map(len, word_bpes))
        word_bpes.append([self.tokenizer.eos_token_id])
        assert len(first) == len(words) == len(word_bpes) - 2   ## raw_word

        lens = list(map(len, word_bpes))
        cum_lens = np.cumsum(lens).tolist()
        first = list(range(cum_lens[-1]))  ## first covers only the positions inside the title

        return word_bpes, first, cum_lens, lens
    
    def get_tokens_from_rag_words(self, words):
        # get tokens from words
        word_bpes = [[self.tokenizer.bos_token_id]]
        first = []  # index of the first bpe of each word
        cur_bpe_len = 1
        matches = re.findall(r'「([^「」]+) ([^「」 ]+)」', words)   # the type is the last word of one 「…」
        for word, ner_category in matches:
            bpes = title_seg.rag_bpes(word, self.tokenizer)
            bpes = self.tokenizer.convert_tokens_to_ids(bpes)
            word_bpes.append(bpes)
            ner_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize("<<"+ner_category+">>"))
            first.append(cur_bpe_len)
            cur_bpe_len += len(ner_id)
            word_bpes.append(ner_id)
        word_bpes.append([self.tokenizer.eos_token_id])

        lens = list(map(len, word_bpes))
        cum_lens = np.cumsum(lens).tolist()
        first = list(range(cum_lens[-1]))  ## first covers only the positions inside the title

        return word_bpes, first, cum_lens, lens

    def process(self, data_bundle):
        
        self.add_tags_to_special_tokens(data_bundle)  

        # convert the tags
        target_shift = len(self.mapping) + 2  

        def prepare_target(ins):
            img_id = ins['img_id']
            
            image_num = 0
            image_tag =''
            image_boxes = np.zeros((self.max_bbox,4),dtype= np.float32)
            image_feature = np.zeros((self.max_bbox, self.region_dim),dtype= np.float32)
            
            if self.image_feature_path:
                ########### Vinvl image feature
                try:
                    img=np.load(os.path.join(self.image_feature_path,str(img_id)+'.jpg.npz'), allow_pickle=True)
                    image_num = img['num_boxes']
                    image_feature_ = img['box_features']
                    if self.normalize:
                        image_feature_ = (image_feature_/np.sqrt((image_feature_**2).sum()))  
                    final_num = min(image_num,self.max_bbox)
                    image_feature[:final_num] = image_feature_[:final_num]
                    image_boxes[:final_num] = img['bounding_boxes'][:final_num]
                    print("image feature loaded."+str(img_id)) 
                except Exception as e:
                    print("Exception:", e)
                    print("no image feature"+str(img_id)) 
            else:
                print("image feature error!")

            raw_words = ins['raw_words']
            for i in range(len(raw_words)):
                if raw_words[i] == ' ':
                    raw_words[i] = '_'
            word_bpes, first, cum_lens, lens = self.get_tokens_from_words(raw_words)
            
            with open(self.raw_file_path, "a") as gpt_file:
                gpt_file.write(img_id + "###" + "".join(map(title_seg.surface, raw_words)) + "\n")
            
            # Get rag_words
            if config.rag_method == 0:
                 rag_words = ""
            elif config.rag_method == 1:
                # Get from dictionary
                # ------------------
                rag_dict = self.get_rag_dict_from_file()
                # train.txt contains 2 malformed blocks whose img_id parses as "";
                # they carry no usable knowledge, so fall back to an empty stream.
                rag_words = rag_dict.get(img_id, "")
                # ------------------
            elif config.rag_method == 2:
                # Get directly
                # ------------------
                rag_words = self.gpt_client.getNERResultStrResponseFomGPT("".join(raw_words))
                with open(self.gpt_path, "a") as gpt_file:
                    gpt_file.write(img_id + "###" + rag_words + "\n")
                # ------------------
            elif config.rag_method == 5:
                # Get description from named entity with entity info by claude
                # ------------------
                rag_words = self.gpt_client.getNERResultStrResponseFomClaude("".join(raw_words))
                with open(self.gpt_path, "a") as gpt_file:
                    gpt_file.write(img_id + "###" + rag_words + "\n")
            
            rag_word_bpes, rag_first, rag_cum_lens, rag_lens = self.get_tokens_from_rag_words(rag_words)

            ###### image_label #######
            aspect_ious_dic ={}   ## {aspect:[iou1,iou2,...]}
            xml_file_path = os.path.join(self.image_annotation_path,img_id+'.xml')
            if os.path.exists(xml_file_path):
                names, gt_boxes = self.read_image_label(img_id)
                assert len(names) > 0, img_id
                IoUs=(torchvision.ops.box_iou(torch.tensor(gt_boxes),torch.tensor(image_boxes))).numpy() #[x,4],[16,4]  ->[x,16]
                
                for i,nn in enumerate(names):  ## for each annotated box
                    cur_iou = IoUs[i]
                    ## no proposal reaches the IoU threshold
                    if max(cur_iou) < config.cur_iou_score_thresh: ## no proposal reaches the IoU threshold
                        self.not_cover +=1  ## note: not_cover counts boxes, not entities
                        if nn not in aspect_ious_dic: ## first box of this name: -1; a name seen before is not changed here
                            aspect_ious_dic[nn] = np.array([-1])  
                    else:
                        self.covered +=1
                        if nn in aspect_ious_dic:  ## the entity has several boxes: update the IoU
                            last_iou = aspect_ious_dic[nn]
                            if last_iou[0] == -1:  
                                aspect_ious_dic[nn] = cur_iou ## take the current IoU
                            else: ## the entity has several boxes and more than one is covered
                                final_iou = np.array([max(last_iou[i],cur_iou[i]) for i in range(len(last_iou))])
                                aspect_ious_dic[nn] = final_iou
                        else:
                            aspect_ious_dic[nn] = cur_iou
            else:
                print(img_id + ".xml file is not existed.")
            
            
           
            region_label = []
            cover_flag = []  ## 0: the entity is depicted, but no proposal covers it; 1: depicted and covered; 2: not depicted
            entities = ins['entities']  # [[ent1, ent2,], [ent1, ent2]]
            for i,e in enumerate(entities):
                e = ins['entity_names'][i]   # the characters of the entity, also with TITLE_SEG
                if e in aspect_ious_dic:
                    ori_ious = aspect_ious_dic[e]
                    ### the entity is not covered
                    if ori_ious[0] == -1:
                        # The entity is annotated with a box, but no proposal reaches the
                        # IoU threshold. The relation is labelled "no region", which the
                        # grounding loss reads as a zero box distribution and therefore
                        # masks out, so the region head sees no supervision from these
                        # entities. The metric still requires a region for them, so they
                        # count as errors and the proposer's coverage caps GMNER.
                        # Labelling them as grounded with a uniform box distribution was
                        # tried in an early version of the model and lowered GMNER: a
                        # uniform target tells the region head nothing about which box
                        # is correct.
                        average_iou = 0.
                        region_label.append(np.array([average_iou]*self.max_bbox + [1.]))
                        cover_flag.append(np.array([0])) ## scored as depicted
                    else:
                        keeped_ious = np.array([iou if iou >0.5 else 0 for iou in ori_ious])
                        norm_iou = keeped_ious / float(sum(keeped_ious))
                        region_label.append(np.append(norm_iou,[0.]))
                        cover_flag.append(np.array([1]))
                    
                else:
                    average_iou = 0.  # 0. # 1 / self.max_bbox
                    region_label.append(np.array([average_iou]*self.max_bbox + [1.]))  
                    cover_flag.append(np.array([2]))
            
            ## a title with only O tags gives [], which fails; pad one row first
            if len(region_label) ==0:
                region_label.append(np.array([0.]*(self.max_bbox +1)))
            if len(cover_flag) ==0:
                cover_flag.append(np.array([2]))

            
            entity_spans = ins['entity_spans']  # [(s1, e1, s2, e2), ()]
            entity_tags = ins['entity_tags']  # [tag1, tag2...]
            target = [0]  
            pairs = []
            
            assert len(entity_spans) == len(entity_tags)
            _word_bpes = list(chain(*word_bpes))
            _rag_word_bpes = list(chain(*rag_word_bpes))
            for idx, (entity, tag) in enumerate(zip(entity_spans, entity_tags)):
                cur_pair = []
                num_ent = len(entity) // 2
                for i in range(num_ent):
                    start = entity[2 * i]
                    end = entity[2 * i + 1]
                    cur_pair_ = []
                    if self.target_type == 'word':
                        cur_pair_.extend([cum_lens[k] for k in list(range(start, end))])
                    elif self.target_type == 'span':
                        cur_pair_.append(cum_lens[start])
                        cur_pair_.append(cum_lens[end]-1)  # it is more reasonable to use ``cur_pair_.append(cum_lens[end-1])``
                    elif self.target_type == 'span_bpe':
                        cur_pair_.extend(
                            list(range(cum_lens[start], cum_lens[start + 1])))  # cum_lens is [1, 3, ...], so position 0 is the first one after cls
                        cur_pair_.extend(
                            list(range(cum_lens[end - 1], cum_lens[end])))  # cum_lens is [1, 3, ...], so position 0 is the first one after cls
                    elif self.target_type == 'bpe':
                        cur_pair_.extend(list(range(cum_lens[start], cum_lens[end])))
                    else:
                        raise RuntimeError("Not support other tagging")
                    cur_pair.extend([p + target_shift for p in cur_pair_])
                for _, (j, word_idx) in enumerate(zip((cur_pair[0], cur_pair[-1]), (0, -1))):
                    j = j - target_shift
                    if 'word' == self.target_type or word_idx != -1:
                        assert _word_bpes[j] == title_seg.unit_bpes(entities[idx][word_idx], self.tokenizer)[0]
                    else:
                        assert _word_bpes[j] == \
                               self.tokenizer.convert_tokens_to_ids(
                                   self.tokenizer.tokenize(entities[idx][word_idx])[-1:])[0]
                assert all([cur_pair[i] < cum_lens[-1] + target_shift for i in range(len(cur_pair))])
                               
                relation = str(int(region_label[idx][-1]))
                if config.uncovered_tag and int(cover_flag[idx][0]) == 0:
                    relation = '2'   # depicted, but no candidate region reaches the IoU threshold
                cur_pair.append(self.mapping2targetid[relation] +2)  ##  entity-region relation
                cur_pair.append(self.mapping2targetid[tag] + 2)  # +2 for the shift
                ### ↑ [span, <<which region>>(+Linear), type] / [span, <<no region>>, type]                
                
                pairs.append([p for p in cur_pair])
                
            target.extend(list(chain(*pairs)))
            target.append(1)  # the eos token

            word_bpes = list(chain(*word_bpes))
            rag_word_bpes = list(chain(*rag_word_bpes))
            if config.switch_rag:
                pass
            else:
                pass
            
            
            dict  = {'tgt_tokens': target, 'target_span': pairs, 'src_tokens': word_bpes,
                    'first': first,'image_tag':image_tag, 'image_feature':image_feature,'region_label':region_label,'cover_flag':cover_flag,'rag_tokens': rag_word_bpes}
            return dict

        data_bundle.apply_more(prepare_target, use_tqdm=False, tqdm_desc='pre. tgt.')  

        data_bundle.set_ignore_type('target_span', 'entities')
        data_bundle.set_ignore_type('image_tag')
        data_bundle.set_ignore_type('region_label', 'cover_flag')
        data_bundle.set_pad_val('tgt_tokens', 1)  # the id of eos
        data_bundle.set_pad_val('src_tokens', self.tokenizer.pad_token_id)

        data_bundle.apply_field(lambda x: len(x), field_name='src_tokens', new_field_name='src_seq_len')
        data_bundle.apply_field(lambda x: len(x), field_name='rag_tokens', new_field_name='rag_seq_len')
        data_bundle.apply_field(lambda x: len(x), field_name='tgt_tokens', new_field_name='tgt_seq_len')
        data_bundle.set_input('tgt_tokens', 'src_tokens', 'src_seq_len', 'tgt_seq_len', 'rag_seq_len', 'first','image_feature','image_tag','rag_tokens')
        data_bundle.set_target('tgt_tokens', 'tgt_seq_len', 'target_span', 'entities','region_label','cover_flag')
        # Use custom padders for variable-length fields
        identity_padder = IdentityPadder()
        region_padder = RegionLabelPadder()
        cover_padder = CoverFlagPadder()
        for _, dataset in data_bundle.iter_datasets():
            for fname in ('target_span', 'entities'):
                if dataset.has_field(fname):
                    dataset.set_padder(fname, identity_padder)
            if dataset.has_field('region_label'):
                dataset.set_padder('region_label', region_padder)
            if dataset.has_field('cover_flag'):
                dataset.set_padder('cover_flag', cover_padder)
        print("not_cover: %d"%(self.not_cover))
        print("covered: %d"%(self.covered))
        return data_bundle

    def process_from_file(self, paths, demo=False) -> DataBundle:
        
        # read the data
        if isinstance(paths, str):
            path = paths
        else:
            path = paths['train']
        
        data_bundle = TwitterNer(demo=demo, tokenizer=self.tokenizer).load(paths)
        
        data_bundle = self.process(data_bundle)
        
        return data_bundle



class TwitterNer(ConllLoader):
   

    def __init__(self, demo=False, tokenizer=None):
        headers = [
            'raw_words', 'target',
        ]
        # most of the data should put the label in the last column.
        super().__init__(headers=headers, indexes=[0, -1])
        self.demo = demo
        self.tokenizer = tokenizer   # needed only for the word-segmented input (TITLE_SEG)
    def read_file(self,filename):
        
        f=open(filename)
        data=[]
        raw_data=[]
        target=[]
        coarse_target=[]
        for line in f:
            if len(line)==0 or line.startswith('-DOCSTART') or line[0]=="\n":
                if len(raw_data) > 0:
                    data.append((raw_data,target, coarse_target))
                    raw_data = []
                    target = []
                    coarse_target=[]
                continue
            splits = line.split('\t')
            if len(splits) == 1: ## Imageid
                raw_data.append(splits[0][:-1])
            else:
                raw_data.append(splits[0])
                target.append(splits[-1][:-1]) 
                coarse_target.append("O")
        if len(raw_data) >0:
            data.append((raw_data,target, coarse_target))
            raw_data = []
            target = []
            coarse_target=[]
        print("The number of samples: "+ str(len(data)))
        return data


    def _load(self, path):
        
        ds = DataSet()
        data = self.read_file(path)
        cut_total = span_total = unit_total = 0
        for raw_words, target, coarse_target in data:
            img_id = raw_words[0][6:]
            raw_words = raw_words[1:]  # drop the first token, raw_words[0] = 'IMGID:...'
            target = iob2(target)      # the same
            spans = _bio_tag_to_spans(target)  # e.g. ('person_other', (8, 10)), counted from 0
            coarse_target = iob2(coarse_target)
            # the characters of each entity, which name its boxes in the xml annotation
            entity_names = [''.join(raw_words[start:end]) for _tag, (start, end) in spans]
            if self.tokenizer is not None and title_seg.enabled():
                # the title as units of Juman++ words and the entity spans over them
                raw_words, unit_spans, cut = title_seg.to_units(
                    raw_words, [se for _tag, se in spans], self.tokenizer)
                spans = [(tag, se) for (tag, _old), se in zip(spans, unit_spans)]
                cut_total += cut
                span_total += len(spans)
                unit_total += len(raw_words)
                target = ['O'] * len(raw_words)
                for tag, (start, end) in spans:
                    target[start:end] = ['B-' + tag] + ['I-' + tag] * (end - start - 1)
            entities = []
            entity_tags = []
            entity_spans = []
            for tag, (start, end) in spans:
                entities.append(raw_words[start:end])
                entity_tags.append(tag.lower())
                entity_spans.append([start, end])

            ds.append(Instance(img_id=img_id, raw_words=raw_words, entities=entities, entity_tags=entity_tags,
                               entity_spans=entity_spans, entity_names=entity_names,
                               raw_target=target, coarse_target=coarse_target))
            if self.demo and len(ds) > 30:
                break
        if len(ds) == 0:
            raise RuntimeError("No data found {}.".format(path))
        if title_seg.enabled():
            print("TITLE_SEG %s: %d units, %d of %d entity spans cut through a unit"
                  % (path, unit_total, cut_total, span_total))
        return ds





if __name__ == '__main__':
    data_bundle = TwitterNer(demo=False).load('data/twitter')
    BartNERPipe(target_type='word', dataset_name='twitter').process(data_bundle)
