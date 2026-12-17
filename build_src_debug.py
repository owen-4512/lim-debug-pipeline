"""Build src_debug/ from the V08 extraction sources (E1-E8 already applied).

Adds E2 (--max refused), E9 (target-sentence labels read from TTseg),
E10 (whitespace-trailing word surprisal, mGPT with and without EOS) and
E11 (zh/ja: no artificial word-start marker or space; WT without boundary term).
Every replacement must match exactly once, otherwise the build stops.
Usage: python build_src_debug.py   (run from any directory)
"""
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
V08, OUT = HERE / 'src_v08', HERE / 'src_debug'
V08_SHA = {  # final_debug_20261203_SsnDzG0J/code/final_source/token-segment == V08
    'nmt_attention.py': 'c8acb1cc5a1a13d58704d030c48cc35a17df849ba07138bdb51178e2bf56ca79',
    'data_util.py': '2d5a14ca8e29a4dc286a476aee2f5174e0475140322e63be33bd51138dd06182',
    'attention_util.py': '16d3fcb45025f5bd18205abc4b73a28fc9c3901d8eb62d40f6d241ab264806ce',
    'data_correction.py': 'd22acb87891e5eb94c7501435478ab17ed79c6050b7123b3cf3454e0e06a416f',
}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f'expected exactly one match for:\n{old}')
    return text.replace(old, new)


E10_HELPERS = r'''def prefix_lm(model, encoded):
    # E10: BOS + all ids, so logits[i] still predicts ids[i] and logits[L]
    # is the prediction after the last token, which WT needs.
    ids, mask = encoded['input_ids'], encoded['attention_mask']
    bos_id = model.config.bos_token_id
    if bos_id is None:
        raise ValueError('The frozen mGPT configuration has no BOS token')
    if ids.size(1) + 1 > model.config.n_positions:
        raise ValueError('mGPT input longer than its context window')
    bos = ids.new_full((ids.size(0), 1), bos_id)
    shifted = torch.cat((bos, ids), dim=1)
    shifted_mask = torch.cat((mask.new_ones((mask.size(0), 1)), mask), dim=1)
    return model(input_ids=shifted, attention_mask=shifted_mask, use_cache=False)


class WordSpans(NamedTuple):
    indices: list
    edges: tuple
    words: tuple


class WTDataset(LineByLineCRITTDatasetByNLLBmGPT):
    # E10: keep word edges next to the subword indices.
    def get_rel_ids(self, tokenized_ids, target_ids, special_token_offset):
        indices = super().get_rel_ids(tokenized_ids, target_ids, special_token_offset)
        edges = tuple(accumulate(map(len, tokenized_ids), initial=special_token_offset))
        return WordSpans(indices, edges, tuple(map(int, target_ids)))

    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq):
        # mGPT marks word starts with a leading space, so restore the spaces.
        spaced = [word if i == 0 else " " + word for i, word in enumerate(src_seq)]
        return super().tokenize_sequence_lm(src_rel_token_ids, spaced)


class WTScorer:
    """Whitespace-trailing word surprisal: raw - cost(boundary before) + cost(boundary after)."""
    def __init__(self, tokenizer, marker, device, *, include_eos=False, require_first_marker=False):
        special_ids = set(tokenizer.all_special_ids)
        self.word_starts = {idx for piece, idx in tokenizer.get_vocab().items()
                            if piece.startswith(marker) and idx not in special_ids}
        if not self.word_starts:
            raise ValueError(f"No word-start tokens found for {marker!r}")
        self.require_first_marker = require_first_marker
        boundary_ids = self.word_starts | {tokenizer.eos_token_id} if include_eos else self.word_starts
        self.boundary_ids = torch.tensor(sorted(boundary_ids), device=device)

    def score(self, logits, labels, spans):
        if spans is None or not spans.indices:
            return np.nan
        tokens = labels[:spans.edges[-1]].tolist()
        edge_weights = Counter()
        for word in spans.words:
            start, end = spans.edges[word:word + 2]
            if start == end or end >= len(logits):
                return np.nan
            if (word or self.require_first_marker) and tokens[start] not in self.word_starts:
                return np.nan
            if any(token in self.word_starts for token in tokens[start + 1:end]):
                return np.nan
            if end < len(tokens) and tokens[end] not in self.word_starts:
                return np.nan
            # The first word keeps its leading cost; shared internal edges cancel.
            if word:
                edge_weights[start] -= 1
            edge_weights[end] += 1

        edges = [edge for edge, weight in edge_weights.items() if weight]
        edge_logits = logits[edges].float()
        costs = edge_logits.logsumexp(dim=-1) - edge_logits.index_select(1, self.boundary_ids).logsumexp(dim=-1)
        correction = sum(edge_weights[edge] * cost for edge, cost in zip(edges, costs.tolist()))
        token_logits = logits[spans.indices].float()
        observed = token_logits.gather(1, labels[spans.indices].unsqueeze(1)).squeeze(1)
        wl = (token_logits.logsumexp(dim=-1) - observed).sum().item()
        return wl + correction
'''

V08_PREFIX_LM = r'''def prefix_lm(model, encoded):
    ids, mask = encoded['input_ids'], encoded['attention_mask']
    bos_id = model.config.bos_token_id
    if bos_id is None:
        raise ValueError('The frozen mGPT configuration has no BOS token')
    bos = ids.new_full((ids.size(0), 1), bos_id)
    shifted = torch.cat((bos, ids[:, :-1]), dim=1)
    shifted_mask = torch.cat((mask.new_ones((mask.size(0), 1)), mask[:, :-1]), dim=1)
    return model(input_ids=shifted, attention_mask=shifted_mask, use_cache=False)
'''

E11_DATA_HELPERS = r'''dcopy = copy.deepcopy

# E11: languages written without spaces between words. Their CRITT words are still encoded one by
# one (the authors' word alignment is kept), but without the word-start marker / space that
# encoding a word on its own adds: only the sentence-initial word keeps it, as in natural input.
NO_SPACE_LANGS = frozenset({'zh', 'ja'})
_NOSPACE = {}


def nospace_encoder(tokenizer):
    """E11: the NLLB tokenizer with Metaspace prepend switched off (no '\u2581' before a word)."""
    key = id(tokenizer)
    if key not in _NOSPACE:
        import json
        from tokenizers import Tokenizer
        spec = json.loads(tokenizer.backend_tokenizer.to_str())
        pre = spec.get('pre_tokenizer') or {}
        if pre.get('type') != 'Metaspace' or pre.get('replacement') != '\u2581':
            raise ValueError(f'E11: unexpected NLLB pre-tokenizer {pre}')
        if 'prepend_scheme' in pre:
            pre['prepend_scheme'] = 'never'
        elif 'add_prefix_space' in pre:
            pre['add_prefix_space'] = False
        else:
            raise ValueError(f'E11: cannot switch off the Metaspace prefix in {pre}')
        same = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        never = Tokenizer.from_str(json.dumps(spec))
        for probe in ('Spielberg', '\u82cf\u4e39', '\u3053\u3068', '\u5317\u4eac'):
            if same.encode(probe, add_special_tokens=False).ids != \
                    tokenizer(probe, add_special_tokens=False)['input_ids']:
                raise ValueError('E11: backend tokenizer differs from the NLLB tokenizer')
            pieces = never.encode(probe, add_special_tokens=False).tokens
            if not pieces or pieces[0].startswith('\u2581'):
                raise ValueError(f'E11: prefix-free encoder still marks the word start: {pieces}')
        _NOSPACE[key] = never
    return _NOSPACE[key]
'''

EDITS = {
    'nmt_attention.py': [
        ('import argparse\nimport os, json, copy\n',
         'import argparse\nfrom collections import Counter\nfrom itertools import accumulate\n'
         'from typing import NamedTuple\nimport os, json, copy\n'),
        (V08_PREFIX_LM, E10_HELPERS),
        ('    args = parser.parse_args()\n',
         '    args = parser.parse_args()\n'
         '    if args.max:\n'
         '        # E2: --max was accepted but never used; refuse it so a command cannot silently change meaning.\n'
         "        raise SystemExit('--max is not implemented: features are means over heads and layers')\n"),
        ('    model.eval()\n    model_lm.eval()\n',
         '    model.eval()\n    model_lm.eval()\n'
         '    # E10: NLLB boundaries are word-start pieces plus EOS; mGPT is scored twice,\n'
         '    # without EOS (primary) and with EOS (sensitivity path).\n'
         '    nllb_wt = WTScorer(tokenizer, "\\u2581", device, include_eos=True, require_first_marker=True)\n'
         '    mgpt_wt = WTScorer(tokenizer_lm, "\\u0120", device)\n'
         '    mgpt_wt_eos = WTScorer(tokenizer_lm, "\\u0120", device, include_eos=True)\n'),
        ('    header += args.labels # + src/tgt POS\n',
         '    header += args.labels # + src/tgt POS\n'
         '    # E10: raw subword sums kept for the regression check; *_eos = mGPT with EOS as a boundary.\n'
         "    header += ['xent_raw', 'xmi_raw', 'src_surp_raw', 'tgt_surp_raw', 'xmi_eos', 'src_surp_eos', 'tgt_surp_eos']\n"),
        ('                dataset = LineByLineCRITTDatasetByNLLBmGPT(tokenizer, tokenizer_lm, session, src_table_file, args.labels,\n'
         '                                                       src_level=args.src_level, tgt_level=args.tgt_level)\n',
         '                dataset = WTDataset(tokenizer, tokenizer_lm, session, src_table_file, args.labels,\n'
         '                                    src_level=args.src_level, tgt_level=args.tgt_level)\n'),
        ('                            src_ids = torch.tensor(src_ids, dtype=torch.long)\n',
         '                            src_spans, src_spans_lm, tgt_spans, tgt_spans_lm = src_ids, src_ids_lm, tgt_ids, tgt_ids_lm\n'
         '                            src_ids, src_ids_lm = src_spans.indices, src_spans_lm.indices\n'
         '                            if tgt_ids is not None:\n'
         '                                tgt_ids, tgt_ids_lm = tgt_spans.indices, tgt_spans_lm.indices\n'
         '                            src_ids = torch.tensor(src_ids, dtype=torch.long)\n'),
        ('                                xent = np.nan\n'
         '                                xmi = np.nan\n'
         '                                tgt_surprisal = np.nan\n',
         '                                xent = np.nan\n'
         '                                xmi = np.nan\n'
         '                                tgt_surprisal = np.nan\n'
         '\n'
         '                            # E10: whitespace-trailing (WT) word surprisal replaces the raw sums.\n'
         '                            raw = [xent, xmi, src_surprisal, tgt_surprisal]\n'
         '                            src_surprisal = mgpt_wt.score(src_oologits, src_tids_lm, src_spans_lm)\n'
         '                            src_surp_eos = mgpt_wt_eos.score(src_oologits, src_tids_lm, src_spans_lm)\n'
         '                            if args.normalize:\n'
         '                                src_surprisal /= len(src_ids_lm)\n'
         '                                src_surp_eos /= len(src_ids_lm)\n'
         '                            if tgt_ids is not None and tgt_ids.size(0) > 0:\n'
         '                                xent = nllb_wt.score(logit, tgt_tids, tgt_spans)\n'
         '                                tgt_surprisal = mgpt_wt.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm)\n'
         '                                tgt_surp_eos = mgpt_wt_eos.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm)\n'
         '                                xmi, xmi_eos = tgt_surprisal - xent, tgt_surp_eos - xent\n'
         '                                if args.normalize:\n'
         '                                    xent /= tgt_len\n'
         '                                    xmi /= tgt_len\n'
         '                                    xmi_eos /= tgt_len\n'
         '                                    tgt_surprisal /= len(tgt_ids_lm)\n'
         '                                    tgt_surp_eos /= len(tgt_ids_lm)\n'
         '                            else:\n'
         '                                xmi_eos = tgt_surp_eos = np.nan\n'),
        ('                            line += list(map(str, y.tolist()))\n',
         '                            line += list(map(str, y.tolist()))\n'
         '                            line += [str(val) for val in raw + [xmi_eos, src_surp_eos, tgt_surp_eos]]\n'),
        # ---------------- E11: zh/ja without artificial word-start markers (applied after E10) ----------------
        ('from data_util import LineByLineCRITTDatasetByNLLBmGPT, to_device, lang_code, extension_by_level\n',
         'from data_util import LineByLineCRITTDatasetByNLLBmGPT, to_device, lang_code, extension_by_level, NO_SPACE_LANGS\n'),
        ('    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq):\n'
         '        # mGPT marks word starts with a leading space, so restore the spaces.\n'
         '        spaced = [word if i == 0 else " " + word for i, word in enumerate(src_seq)]\n'
         '        return super().tokenize_sequence_lm(src_rel_token_ids, spaced)\n',
         '    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq, lang=None):\n'
         '        # mGPT marks word starts with a leading space, so restore the spaces.\n'
         '        # E11: not for languages written without spaces (zh, ja): their words are concatenated.\n'
         '        if lang in NO_SPACE_LANGS:\n'
         '            return super().tokenize_sequence_lm(src_rel_token_ids, src_seq, lang)\n'
         '        spaced = [word if i == 0 else " " + word for i, word in enumerate(src_seq)]\n'
         '        return super().tokenize_sequence_lm(src_rel_token_ids, spaced, lang)\n'),
        ('    def score(self, logits, labels, spans):\n',
         '    def score(self, logits, labels, spans, spaced=True):\n'
         '        # E11: spaced=False (zh, ja): the text has no word-start markers, so no boundary is\n'
         '        # moved and WT equals the raw sum over the word\'s pieces.\n'),
        ('            if start == end or end >= len(logits):\n'
         '                return np.nan\n',
         '            if start == end or end >= len(logits):\n'
         '                return np.nan\n'
         '            if not spaced:  # E11\n'
         '                continue\n'),
        ('    parser.add_argument("--mgpt-model", default="sberbank-ai/mGPT")\n',
         '    parser.add_argument("--mgpt-model", default="sberbank-ai/mGPT")\n'
         '    parser.add_argument("--only_tgt_langs", nargs="*", default=None,\n'
         '                        help="E11: extract only sessions with these target languages (spliced into a full run)")\n'),
        ('    outf = open(args.outputf, "w", encoding="utf-8")\n',
         '    if args.only_tgt_langs:  # E11: partial re-extraction, same session order as the full run\n'
         '        corpora_sessions = {corpus: [sess for sess in sessions if sess[\'target\'] in args.only_tgt_langs]\n'
         '                            for corpus, sessions in corpora_sessions.items()}\n'
         '\n'
         '    outf = open(args.outputf, "w", encoding="utf-8")\n'),
        ('                            src_surprisal = mgpt_wt.score(src_oologits, src_tids_lm, src_spans_lm)\n'
         '                            src_surp_eos = mgpt_wt_eos.score(src_oologits, src_tids_lm, src_spans_lm)\n',
         '                            # E11: no word boundaries to move in zh/ja text\n'
         '                            src_spaced = dataset.src_lang not in NO_SPACE_LANGS\n'
         '                            tgt_spaced = dataset.tgt_lang not in NO_SPACE_LANGS\n'
         '                            src_surprisal = mgpt_wt.score(src_oologits, src_tids_lm, src_spans_lm, spaced=src_spaced)\n'
         '                            src_surp_eos = mgpt_wt_eos.score(src_oologits, src_tids_lm, src_spans_lm, spaced=src_spaced)\n'),
        ('                                xent = nllb_wt.score(logit, tgt_tids, tgt_spans)\n'
         '                                tgt_surprisal = mgpt_wt.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm)\n'
         '                                tgt_surp_eos = mgpt_wt_eos.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm)\n',
         '                                xent = nllb_wt.score(logit, tgt_tids, tgt_spans, spaced=tgt_spaced)\n'
         '                                tgt_surprisal = mgpt_wt.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm, spaced=tgt_spaced)\n'
         '                                tgt_surp_eos = mgpt_wt_eos.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm, spaced=tgt_spaced)\n'),
    ],
    'data_util.py': [
        ('                    label_vals[label] = get_sentence_label_value(tgt_sent_id, label, source=True)\n',
         '                    # E9: target-sentence labels live in the TTseg rows.\n'
         '                    label_vals[label] = get_sentence_label_value(tgt_sent_id, label, source=False)\n'),
        # ---------------- E11 ----------------
        ('dcopy = copy.deepcopy\n', E11_DATA_HELPERS),
        ('        # for nllb, a translation model\n'
         '        processed_src_seq = src_seq\n'
         '        src_ids = [\n'
         '            self.tokenizer(tok, return_tensors=\'pt\', padding=False, add_special_tokens=False)["input_ids"].view(-1)\n'
         '            for tok in processed_src_seq]\n',
         '        # for nllb, a translation model\n'
         '        processed_src_seq = src_seq\n'
         '        # E11: zh/ja words after the first are encoded without the word-start marker\n'
         '        nospace = nospace_encoder(self.tokenizer) if lang in NO_SPACE_LANGS else None\n'
         '        src_ids = [\n'
         '            self.tokenizer(tok, return_tensors=\'pt\', padding=False, add_special_tokens=False)["input_ids"].view(-1)\n'
         '            if nospace is None or k == 0 else\n'
         '            torch.tensor(nospace.encode(tok, add_special_tokens=False).ids, dtype=torch.long)\n'
         '            for k, tok in enumerate(processed_src_seq)]\n'),
        ('                src_pos_ids_lm, src_ids_lm, src_att_lm = self.tokenize_sequence_lm(src_rel_token_ids, src_seq)\n'
         '                tgt_pos_ids_lm, tgt_ids_lm, tgt_att_lm = self.tokenize_sequence_lm(tgt_rel_token_ids, tgt_seq)\n',
         '                src_pos_ids_lm, src_ids_lm, src_att_lm = self.tokenize_sequence_lm(src_rel_token_ids, src_seq, self.src_lang)  # E11\n'
         '                tgt_pos_ids_lm, tgt_ids_lm, tgt_att_lm = self.tokenize_sequence_lm(tgt_rel_token_ids, tgt_seq, self.tgt_lang)  # E11\n'),
        ('    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq):\n',
         '    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq, lang=None):  # E11: lang selects spacing in WTDataset\n'),
    ],
}


def main():
    OUT.mkdir(exist_ok=True)
    for name in ('nmt_attention.py', 'data_util.py', 'attention_util.py', 'data_correction.py'):
        raw = (V08 / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != V08_SHA[name]:
            raise SystemExit(f'{name} is not the frozen V08 source')
        text = raw.decode('ascii')
        for old, new in EDITS.get(name, []):
            text = replace_once(text, old, new)
        (OUT / name).write_bytes(text.encode('ascii'))
        print(name, hashlib.sha256(text.encode('ascii')).hexdigest())


if __name__ == '__main__':
    main()
