# coding:utf-8
"""Segment the titles and the LLM entity strings into words with Juman++.

ku-nlp/bart-large-japanese was pre-trained on text segmented into words by
Juman++ 2.0.0-rc3, each word then split into sentencepiece sub-words. NERGL
feeds the title one character at a time, so BART sees every character as a
word of its own. This script writes the Juman++ segmentation of every cartouche
of every title, and of every entity string of the LLM output files, so that a
run with TITLE_SEG=<output> gives BART its pre-training input format without
calling Juman++ during training (see model/span_text.py).

Usage:
  python3 data_processing/dataset/segment_titles.py --jumanpp /path/to/jumanpp \
      --out data/Ukiyoe1000/jumanpp_seg.json \
      --llm saved_model/gpt_ner_res_sol_v2.txt [--llm another_file.txt]
"""
import argparse
import glob
import json
import os
import re
import subprocess

RAG = re.compile(r'「([^「」]+) ([^「」 ]+)」')   # the pattern of data_pipe.get_tokens_from_rag_words


def cartouches(path):
    """the runs of characters between the spaces of each title in a CoNLL file"""
    out, cur = set(), []
    for line in open(path, encoding='utf-8'):
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 2:              # an IMGID line or a blank line ends a run
            if cur:
                out.add(''.join(cur))
            cur = []
            continue
        tok = parts[0]
        if tok == ' ' or tok == '':
            if cur:
                out.add(''.join(cur))
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.add(''.join(cur))
    return out


def segment(strings, jumanpp):
    strings = sorted(strings)
    res = subprocess.run([jumanpp, '--segment'], input='\n'.join(strings) + '\n',
                         capture_output=True, text=True, check=True).stdout.split('\n')
    seg, bad = {}, []
    for s, line in zip(strings, res):
        words = line.split(' ')
        if ''.join(words) == s:
            seg[s] = words
        else:                           # Juman++ changed the characters: keep them as one word
            seg[s] = [s]
            bad.append(s)
    return seg, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jumanpp', required=True)
    ap.add_argument('--data', default='data/Ukiyoe1000/cv')
    ap.add_argument('--llm', action='append', default=[])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    strings = set()
    for f in glob.glob(os.path.join(a.data, 'fold*', '*.txt')):
        strings |= cartouches(f)
    n_title = len(strings)
    for f in a.llm:
        for line in open(f, encoding='utf-8'):
            if '###' in line:
                strings |= {w for w, _t in RAG.findall(line.split('###', 1)[1]) if w and ' ' not in w}
    strings.discard('')
    seg, bad = segment(strings, a.jumanpp)
    version = subprocess.run([a.jumanpp, '--version'], capture_output=True, text=True).stdout.strip()
    json.dump({'segmenter': version, 'words': seg}, open(a.out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=0)
    print('%d strings (%d title cartouches), %d kept whole because Juman++ changed them -> %s'
          % (len(seg), n_title, len(bad), a.out))
    for s in bad[:20]:
        print('  kept whole:', s)


if __name__ == '__main__':
    main()
