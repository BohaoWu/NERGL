# coding:utf-8
"""Word-segmented title input for NERGL, switched on by TITLE_SEG=<segmentation file>.

By default the title is fed one character at a time: every character is a word
of its own, which BART tokenises as '▁' + character ('▁東', '▁海', '▁道'), and the
decoder points at characters. ku-nlp/bart-large-japanese was pre-trained on text
segmented into words by Juman++, each word split into sentencepiece pieces
('▁東海道'). With TITLE_SEG set, each cartouche is segmented into its Juman++
words (data_processing/dataset/segment_titles.py), each word is split into its
sentencepiece pieces, and every piece becomes one input unit, which the decoder
points at instead of a character.

A unit is written as its surface form, with a leading '▁' when it starts a word
('▁東海道', '▁五十', '三'), so that the unit string alone gives both its text and
its token ids. A bare '▁' piece, which sentencepiece emits before a character it
cannot join to the word start, is merged into the piece after it ('▁璃'). The
cartouche separator stays the unit '_' of the character input. An entity whose
boundary falls inside a unit is mapped to the units that cover it.
Without TITLE_SEG every function here gives the behaviour of the character input.
"""
import bisect
import json

from data_processing import config

MARK = '▁'
_TABLE = None


def enabled():
    return bool(config.title_seg)


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = json.load(open(config.title_seg, encoding='utf-8'))['words'] if enabled() else {}
    return _TABLE


def surface(unit):
    """the characters of a unit; titles never contain '▁'"""
    return unit.replace(MARK, '')


def unit_bpes(unit, tokenizer):
    """token ids of one unit of the title"""
    if not enabled() or unit == '_':
        return tokenizer.convert_tokens_to_ids(tokenizer.tokenize(unit))
    ids = tokenizer.convert_tokens_to_ids
    if unit.startswith(MARK):
        if len(unit) > 1 and ids(unit) != tokenizer.unk_token_id:
            return [ids(unit)]
        return [ids(MARK)] + ([ids(unit[1:])] if len(unit) > 1 else [])   # unk for an unknown character
    return [ids(unit)]


def rag_bpes(word, tokenizer):
    """tokens of an entity string of the LLM output: tokenised as a whole by default,
    word by word after its Juman++ segmentation with TITLE_SEG"""
    if not enabled():
        return tokenizer.tokenize(word)
    return [p for w in table().get(word, [word]) for p in tokenizer.tokenize(w)]


def word_units(word, tokenizer):
    """the units of one Juman++ word"""
    enc = tokenizer(word, add_special_tokens=False, return_offsets_mapping=True)
    units, pending = [], ''
    for tok, (a, b) in zip(tokenizer.convert_ids_to_tokens(enc['input_ids']), enc['offset_mapping']):
        if tok == MARK:
            pending = MARK
            continue
        units.append((pending or (MARK if tok.startswith(MARK) else '')) + word[a:b])
        pending = ''
    if ''.join(surface(u) for u in units) != word:      # never seen; keep the characters
        units = [MARK + c for c in word]
    return units


def title_units(chars, tokenizer):
    """units of a title given as characters, spaces between the cartouches, and the
    character offsets [start, end) of every unit"""
    units, spans, i, n = [], [], 0, len(chars)
    assert all(len(c) == 1 for c in chars), 'title tokens must be single characters'
    while i < n:
        if chars[i] == ' ':
            units.append(' ')
            spans.append((i, i + 1))
            i += 1
            continue
        j = i
        while j < n and chars[j] != ' ':
            j += 1
        cart = ''.join(chars[i:j])
        pos = i
        for w in table().get(cart, list(cart)):
            for u in word_units(w, tokenizer):
                units.append(u)
                spans.append((pos, pos + len(surface(u))))
                pos += len(surface(u))
        assert pos == j, cart
        i = j
    return units, spans


def to_units(chars, char_spans, tokenizer):
    """the title as units and the entity spans [start, end) as unit spans;
    also the number of spans that do not start and end on a unit boundary"""
    units, spans = title_units(chars, tokenizer)
    starts = [a for a, _b in spans]
    out, cut = [], 0
    for s, e in char_spans:
        us = bisect.bisect_right(starts, s) - 1
        ue = bisect.bisect_right(starts, e - 1)
        out.append((us, ue))
        cut += not (spans[us][0] == s and spans[ue - 1][1] == e)
    return units, out, cut
