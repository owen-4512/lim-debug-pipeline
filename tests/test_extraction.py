"""Unit tests for E9 (target-sentence labels) and E10 (WT scorer).

Run:  python tests/test_extraction.py   (needs torch, transformers, pandas)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src_debug'))
import data_util  # noqa: E402
import nmt_attention as nmt  # noqa: E402


class ToyTokenizer:
    """Vocabulary: 0 pad, 1 eos, 2-4 word starts ('Gx'), 5-9 continuation pieces."""
    all_special_ids = [0, 1]
    eos_token_id = 1

    def get_vocab(self):
        vocab = {'<pad>': 0, '</s>': 1}
        vocab.update({f'G{i}': i for i in (2, 3, 4)})
        vocab.update({f'c{i}': i for i in range(5, 10)})
        return vocab


def nll(logits, label):
    return (torch.logsumexp(logits, -1) - logits[label]).item()


def boundary_cost(logits, ids):
    return (torch.logsumexp(logits, -1) - torch.logsumexp(logits[ids], -1)).item()


def toy_case(offset):
    torch.manual_seed(0)
    words = [[2, 5], [3], [4, 6, 7], [2]]          # four words, each starts with a G piece
    labels = torch.tensor([9] * offset + [t for w in words for t in w] + [1])
    logits = torch.randn(len(labels) + 1, 10)
    edges = [offset]
    for w in words:
        edges.append(edges[-1] + len(w))
    return words, labels, logits, tuple(edges)


def spans(edges, chosen):
    indices = [i for w in chosen for i in range(edges[w], edges[w + 1])]
    return nmt.WordSpans(indices, edges, tuple(chosen))


def test_wt_matches_definition_and_telescopes():
    for offset, first_marker in ((0, False), (1, True)):
        words, labels, logits, edges = toy_case(offset)
        for include_eos in (False, True):
            scorer = nmt.WTScorer(ToyTokenizer(), 'G', 'cpu', include_eos=include_eos,
                                  require_first_marker=first_marker)
            bset = [2, 3, 4] + ([1] if include_eos else [])
            singles = []
            for w in range(len(words)):
                raw = sum(nll(logits[i], labels[i]) for i in range(edges[w], edges[w + 1]))
                expected = raw + boundary_cost(logits[edges[w + 1]], bset)
                if w:
                    expected -= boundary_cost(logits[edges[w]], bset)
                got = scorer.score(logits, labels, spans(edges, [w]))
                assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-5), (w, got, expected)
                singles.append(got)
            for chosen in ([1, 2], [0, 1, 2, 3], [2, 3]):
                joint = scorer.score(logits, labels, spans(edges, chosen))
                assert math.isclose(joint, sum(singles[w] for w in chosen), rel_tol=1e-5, abs_tol=1e-5)


def test_wt_rejects_broken_boundaries():
    words, labels, logits, edges = toy_case(0)
    scorer = nmt.WTScorer(ToyTokenizer(), 'G', 'cpu')
    broken = labels.clone()
    broken[edges[2]] = 5                           # word 2 no longer starts with a marker
    assert np.isnan(scorer.score(logits, broken, spans(edges, [2])))
    assert np.isnan(scorer.score(logits, broken, spans(edges, [1])))   # next word must start with a marker
    assert np.isnan(scorer.score(logits[:edges[-1]], labels, spans(edges, [3])))  # no logit after the word
    assert np.isnan(scorer.score(logits, labels, nmt.WordSpans([], edges, ())))


def test_prefix_lm_alignment():
    class Config:
        bos_token_id, n_positions = 7, 16

    class Echo:
        config = Config()

        def __call__(self, input_ids, attention_mask, use_cache):
            return input_ids, attention_mask

    ids = torch.tensor([[3, 4, 5], [6, 8, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    shifted, shifted_mask = nmt.prefix_lm(Echo(), {'input_ids': ids, 'attention_mask': mask})
    assert shifted.tolist() == [[7, 3, 4, 5], [7, 6, 8, 0]]
    assert shifted_mask.tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]


def test_target_sentence_label_uses_ttseg():
    ds = data_util.LineByLineCRITTDatasetByNLLBmGPT.__new__(data_util.LineByLineCRITTDatasetByNLLBmGPT)
    ds.labels = ['TrtS', 'TrtT', 'Dur']
    ds.sentence_table = pd.DataFrame({'STseg': ['1', '2', '3'], 'TTseg': ['3', '1', '2'],
                                      'TrtS': ['10', '20', '30'], 'TrtT': ['100', '200', '300'],
                                      'Dur': ['1000', '2000', '3000']})
    row = {'TrtS': '5', 'TrtT': '6', 'Dur': '7'}
    ds.src_level, ds.tgt_level = 'token', 'sentence'
    # Target sentence id 0 (TTseg 1) is the second table row; STseg 1 would be the first.
    assert ds.extract_label_values(row, src_sent_id=2, tgt_sent_id=0) == [5.0, 200.0, 2000.0]
    ds.src_level, ds.tgt_level = 'sentence', 'token'
    assert ds.extract_label_values(row, src_sent_id=2, tgt_sent_id=0) == [30.0, 6.0, 7.0]
    ds.src_level, ds.tgt_level = 'token', 'segment'
    assert ds.extract_label_values(row, src_sent_id=2, tgt_sent_id=0) == [5.0, 6.0, 7.0]


if __name__ == '__main__':
    for name, func in list(globals().items()):
        if name.startswith('test_'):
            func()
            print('PASS', name)
