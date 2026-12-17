"""Unit tests for E11 (zh/ja target text without artificial word-start markers).

  python tests/test_e11.py NLLB_TOKENIZER_DIR TRANSLOG

Checks, with the real NLLB tokenizer and every zh/ja target sentence of the Translog:
  - per CRITT word: the first word keeps its '▁' piece, no later word carries one;
  - no word is left without a piece, so the authors' word alignment (get_rel_ids) still holds;
  - the pieces of each word equal encoding the word alone without the prefix (no other change);
  - other languages, and zh/ja source sentences, are encoded exactly as before (one call per word);
  - mGPT input: spaces are restored for spaced languages only;
  - WT with spaced=False equals the raw sum over the word's pieces.
"""
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src_debug'))
sys.path.insert(0, str(HERE / 'tests'))
import data_util  # noqa: E402
import nmt_attention as nmt  # noqa: E402
from test_extraction import ToyTokenizer, toy_case, spans, nll  # noqa: E402

SP = '▁'


def load_tokenizer(path):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    except Exception:   # transformers 5 wants config.json next to the tokenizer files
        from transformers import NllbTokenizerFast
        tok = NllbTokenizerFast(tokenizer_file=str(Path(path) / 'tokenizer.json'))
    if not hasattr(tok, 'lang_code_to_id'):
        tok.lang_code_to_id = {c: tok.convert_tokens_to_ids(c) for c in data_util.lang_code.values()}
    return tok


def dataset(tok):
    ds = data_util.LineByLineCRITTDatasetByNLLBmGPT.__new__(data_util.LineByLineCRITTDatasetByNLLBmGPT)
    ds.tokenizer = tok
    return ds


def test_nllb(tok, translog):
    ds = dataset(tok)
    counts = {}
    for sessions in translog.values():
        for s in sessions:
            lang = s['target']
            if lang not in ('zh', 'ja', 'da', 'de'):
                continue
            for sent in s.get('target_tokens') or []:
                words = [w for w in sent if w is not None]
                if not words:
                    continue
                _, rel, ids, _ = ds.tokenize_sequence(None, list(range(len(words))), words, lang, target=True)
                _, _, src_ids, _ = ds.tokenize_sequence(None, None, words, lang)   # source side: as the authors do it
                assert src_ids.tolist()[1:-1] == [i for w in words for i in tok(w, add_special_tokens=False)['input_ids']]
                ids = ids.tolist()
                assert ids[0] == tok.lang_code_to_id[data_util.lang_code[lang]] and ids[-1] == tok.eos_token_id
                per_word = [tok(w, add_special_tokens=False)['input_ids'] for w in words]
                if lang in data_util.NO_SPACE_LANGS:
                    never = data_util.nospace_encoder(tok)
                    expected = [per_word[0]] + [never.encode(w, add_special_tokens=False).ids for w in words[1:]]
                    assert all(expected), 'a word without pieces'
                    starts = [tok.convert_ids_to_tokens(w[0]) for w in expected]
                    assert starts[0].startswith(SP), starts[:3]
                    # a word-initial marker only for the first word; a space inside a CRITT word
                    # (e.g. 'マイル x') is real text and keeps its marker
                    assert not any(p.startswith(SP) for p in starts[1:]), (words, starts)
                else:
                    expected = per_word
                assert ids[1:-1] == [i for w in expected for i in w]
                assert rel == list(range(1, 1 + sum(map(len, expected))))   # every piece of every word
                c = counts.setdefault(lang, [0, 0, 0])
                c[0] += 1
                c[1] += sum(map(len, per_word))
                c[2] += len(ids) - 2
    for lang, (n, before, after) in sorted(counts.items()):
        print(f'  {lang}: {n} sentences, NLLB pieces {before} -> {after}')
    assert counts.get('zh') and counts.get('ja')
    assert counts['da'][1] == counts['da'][2] and counts['de'][1] == counts['de'][2]


def test_mgpt_spacing():
    seen = []

    class Recorder(nmt.WTDataset):
        def __init__(self):
            pass

    def base(self, rel, seq, lang=None):
        seen.append(list(seq))
        return rel, None, None
    original = data_util.LineByLineCRITTDatasetByNLLBmGPT.tokenize_sequence_lm
    data_util.LineByLineCRITTDatasetByNLLBmGPT.tokenize_sequence_lm = base
    try:
        r = Recorder()
        for lang in ('en', 'zh', 'ja', 'da'):
            r.tokenize_sequence_lm([0], ['a', 'b', 'c'], lang)
    finally:
        data_util.LineByLineCRITTDatasetByNLLBmGPT.tokenize_sequence_lm = original
    assert seen == [['a', ' b', ' c'], ['a', 'b', 'c'], ['a', 'b', 'c'], ['a', ' b', ' c']], seen


def test_wt_unspaced_is_raw():
    for offset in (0, 1):
        words, labels, logits, edges = toy_case(offset)
        broken = labels.clone()
        broken[edges[2]] = 5          # no marker at a word start: fine without spaces
        for include_eos in (False, True):
            scorer = nmt.WTScorer(ToyTokenizer(), 'G', 'cpu', include_eos=include_eos, require_first_marker=True)
            for chosen in ([0], [1], [2], [1, 2], [0, 1, 2, 3]):
                raw = sum(nll(logits[i], broken[i]) for w in chosen for i in range(edges[w], edges[w + 1]))
                got = scorer.score(logits, broken, spans(edges, chosen), spaced=False)
                assert math.isclose(got, raw, rel_tol=1e-6, abs_tol=1e-6), (chosen, got, raw)
            assert math.isnan(scorer.score(logits[:edges[-1]], labels, spans(edges, [3]), spaced=False))


if __name__ == '__main__':
    tok = load_tokenizer(sys.argv[1])
    translog = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
    test_nllb(tok, translog)
    print('PASS test_nllb')
    test_mgpt_spacing()
    print('PASS test_mgpt_spacing')
    test_wt_unspaced_is_raw()
    print('PASS test_wt_unspaced_is_raw')
