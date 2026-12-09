NERGL: Named Entity Recognition and Grounding with Large Language Models for Ukiyo-E Artworks
=============================================================================================

📄 [Paper](https://link.springer.com/chapter/10.1007/978-3-032-06136-2_1)  |  🤗 [Model](https://huggingface.co/BohaoWu/NERGL)  |  🗂️ [Dataset](https://huggingface.co/datasets/BohaoWu/Ukiyoe_MNERG)  |  📜 [Demo](https://huggingface.co/spaces/BohaoWu/NERGL-demo)

Official code for our TPDL 2025 paper and its journal extension.

NERGL finds the named entities in the title of an ukiyo-e (浮世絵) print, types them, and links each one
to the region of the print that depicts it, or marks it as not depicted. A Japanese BART model reads
the title, the answer of a large language model (LLM) to the same title, and candidate regions from a
region proposer.

## Dataset

The Ukiyo-e MNERG dataset is on Hugging Face:
[BohaoWu/Ukiyoe_MNERG](https://huggingface.co/datasets/BohaoWu/Ukiyoe_MNERG).

- 1,086 prints (736 yakusha-e, 350 meisho-e) from the
  [Japanese Prints (Ukiyo-e) and Paintings Portal Database](https://www.dh-jac.net/db/nishikie/search_portal.php?lang=en)
  of the Art Research Center, Ritsumeikan University
- 2,555 entity mentions of four types: Character (替名, 809), Act (演目, 109), Actor (役者, 706), and
  Location (地名, 931)
- 1,535 boxes for the 1,492 mentions that name a depicted entity, and the five-fold split used in the article

| Path | Content |
|---|---|
| `txt/` | the original train / dev / test split, BIO tags per character |
| `cv/fold{0..4}/` | the five-fold split: about 783 train, 86 dev, and 217 test prints per fold |
| `xml/` | box annotations, one Pascal VOC file per print; the box label is the entity string |
| `features/Ukiyoe1000_*.zip` | region proposals and features of VinVL and the other proposers in the comparison |
| `knowledge/gpt_ner_res_sol_v2.txt` | the LLM output: the answer of GPT-6.1 Sol for each title |
| `images.csv` | source URL and SHA-256 of each print's image |

The images are not redistributed. `script/download.py` fetches them from the Art Research Center and
checks each hash (see [Setup](#setup)). Please use them under the Center's terms of use. The trained
weights of one run (fold 0, seed 16) are at [BohaoWu/NERGL](https://huggingface.co/BohaoWu/NERGL).

## Project Structure

```
├── model/                  # Model architecture (BART-based multi-concat)
├── data_processing/        # Data preprocessing, evaluation, and LLM-based RAG
├── script/                 # train.py, test.py, and run.sh (every experiment in the article)
└── .env.example            # API key configuration template
```

## Requirements

- Python 3.8+
- PyTorch 2.x (CUDA)
- transformers >= 4.x
- fastNLP 0.6.0
- fitlog

## Setup

1. Clone the repository:

```bash
git clone https://github.com/BohaoWu/NERGL.git
cd NERGL
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure API keys (optional, for RAG mode):

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

4. Download the data and models:

```bash
python3 script/download.py          # dataset, CV splits, VinVL features, knowledge cache, BART
```

It fetches the annotations, splits, region features and knowledge cache from the dataset
[BohaoWu/Ukiyoe_MNERG](https://huggingface.co/datasets/BohaoWu/Ukiyoe_MNERG), and BART from
[ku-nlp/bart-large-japanese](https://huggingface.co/ku-nlp/bart-large-japanese). The prints are not
redistributed: they are fetched from the Art Research Center, Ritsumeikan University, and checked
against the SHA-256 recorded with the annotations. `--proposers` adds the region features of the
proposer comparison and `--model` the trained weights ([BohaoWu/NERGL](https://huggingface.co/BohaoWu/NERGL)).

Every path (dataset, models, outputs, logs) is set in `data_processing/config.py` and can be changed
in `.env` (see `.env.example`). Relative paths are read from the repository root, so the clone can
live anywhere. `data/`, `download_model/` and `saved_model/` are not in the repository.

## Usage

### Training

```bash
bash script/run.sh nergl          # every experiment: see script/README.md
```

A single run calls `python3 script/train.py ...` from the repository root; `script/run.sh` shows the full arguments.

To reproduce the journal article, use the code at tag `paper-r1`:

```bash
git checkout paper-r1
```

### Evaluation

```bash
python3 data_processing/evaluation/score_cv.py --table all
```

## Results

Five-fold cross-validation over all 1086 prints (2555 entity mentions), three seeds per fold; the
prediction counts of the fifteen runs are pooled before scoring. These are the numbers of the journal
version of the article, obtained with the code at tag `paper-r1`. `data_processing/evaluation/score_cv.py`
reproduces the trained systems and `data_processing/evaluation/score_llm.py` the LLMs.

### NER and GMNER

| System | NER P | NER R | NER F1 | GMNER P | GMNER R | GMNER F1 |
|--------|------:|------:|-------:|--------:|--------:|---------:|
| BERT | 79.49 | 81.17 | 80.33 | 32.27\* | 32.95\* | 32.61\* |
| BERT-CRF | 79.42 | 80.43 | 79.92 | 32.32\* | 32.73\* | 32.53\* |
| MAF | 79.55 | 81.45 | 80.49 | 32.53\* | 33.31\* | 32.91\* |
| HVPNeT | 81.93 | 81.89 | 81.91 | 33.42\* | 33.40\* | 33.41\* |
| ITA | 80.92 | 82.01 | 81.46 | 33.21\* | 33.66\* | 33.43\* |
| MKGformer | 81.27 | 80.77 | 81.02 | 33.29\* | 33.09\* | 33.19\* |
| H-Index (NERGL without the LLM output) | 77.07 | 78.16 | 77.61 | 57.76 | 58.58 | 58.17 |
| **NERGL** | **82.19** | **83.12** | **82.65** | **62.49** | **63.26** | **62.87** |
| GPT-6.1 Sol | 76.03 | 78.40 | 77.20 | 55.84 | 57.57 | 56.69 |
| GPT-5.5 | 74.72 | 77.53 | 76.10 | 37.28 | 38.68 | 37.97 |
| GPT-5.4 | 75.47 | 76.48 | 75.97 | 35.69 | 36.16 | 35.93 |
| Gemma 4 31B | 66.92 | 72.68 | 69.68 | 31.24 | 33.93 | 32.53 |
| GPT-6 Luna | 73.51 | 73.31 | 73.41 | 32.50 | 32.41 | 32.45 |
| GPT-4.1 | 62.21 | 71.51 | 66.53 | 25.77 | 29.63 | 27.57 |
| Qwen2.5-72B | 54.95 | 65.01 | 59.56 | 18.26 | 21.60 | 19.79 |

\* NER-only systems, scored by answering "not depicted" for every recognised entity. The LLMs receive the
image, the title, and the same 18 VinVL candidate regions as NERGL, with no training on our data.
Qwen2.5-72B reads only text, so it receives the same prompt without the image.

### Region proposers

The full model retrained for each configuration, for 30 epochs instead of 50, so the VinVL row scores
below NERGL in the table above (GMNER F1 61.83 instead of 62.87). Coverage is the share of the 1492
depicted mentions that some candidate region covers at IoU above 0.5. Grounding accuracy is the share
of the depicted mentions for which the model outputs the span of the entity and selects such a region.

| Proposer | Regions per image | Coverage (%) | Grounding accuracy (%) | GMNER F1 |
|----------|------------------:|-------------:|-----------------------:|---------:|
| Grounding DINO (10 object types) | 17.9 | **93.2** | **56.55** | **62.18** |
| GDINO-P (Grounding DINO, 30 object types) | 18.0 | 92.0 | 55.70 | 61.92 |
| VinVL | 16.0 | 91.1 | 55.67 | 61.83 |
| Florence-2 | 7.3 | 91.6 | 53.40 | 60.53 |
| RT-DETR-x | 17.9 | 88.8 | 47.43 | 57.34 |
| CLIP ViT-L/14 (on the YOLOv8x boxes) | 4.2 | 60.7 | 40.15 | 53.33 |
| YOLOv8x | 4.2 | 60.7 | 38.85 | 52.32 |

Coverage, not the number of regions, largely determines the grounding result (Spearman's ρ = 0.95
between coverage and both grounding accuracy and GMNER F1).

## RAG Configuration

RAG mode can be configured in `data_processing/config.py`:

- `switch_rag`: Enable/disable RAG enhancement
- `rag_method`: RAG source (0: disabled, 1: from dict file, 2: GPT directly, 5: Claude)

## Citation

If you find this work useful, please cite our paper:

```bibtex
@InProceedings{10.1007/978-3-032-06136-2_1,
  author="Wu, Bohao and Maeda, Akira",
  title="NERGL: Named Entity Recognition and Grounding with Large Language Models for Ukiyo-E Artworks",
  booktitle="New Trends in Theory and Practice of Digital Libraries",
  year="2026",
  publisher="Springer Nature Switzerland",
  address="Cham",
  pages="3--13",
  isbn="978-3-032-06136-2"
}
```

## Acknowledgements

- [GMNER](https://github.com/NUSTM/GMNER) (ACL 2023: [Grounded Multimodal Named Entity Recognition on Social Media](https://aclanthology.org/2023.acl-long.508.pdf)), on which this code is based
- [BARTNER](https://github.com/yhcc/BARTNER)
- The prints and titles come from the [Japanese Prints (Ukiyo-e) and Paintings Portal Database](https://www.dh-jac.net/db/nishikie/search_portal.php?lang=en) of the Art Research Center, Ritsumeikan University
- [ku-nlp/bart-large-japanese](https://huggingface.co/ku-nlp/bart-large-japanese) (backbone) and [VinVL](https://github.com/pzzhang/VinVL) (default region proposer)
- Baselines: [MAF](https://github.com/xubodhu/MAF), [HVPNeT](https://github.com/zjunlp/HVPNeT), and [MKGformer](https://github.com/zjunlp/MKGformer) (official code), and ITA (our reimplementation, following [Alibaba-NLP/KB-NER](https://github.com/Alibaba-NLP/KB-NER))

This work was supported by JST SPRING, Grant Number JPMJSP2101, and JSPS KAKENHI Grant Number 23K11780.
