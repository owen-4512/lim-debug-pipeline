import argparse
from collections import Counter
from itertools import accumulate
from typing import NamedTuple
import os, json, copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer
from data_util import LineByLineCRITTDatasetByNLLBmGPT, to_device, lang_code, extension_by_level, NO_SPACE_LANGS
from attention_util import dummy_attention_by_batch, src_seq_att, tgt_seq_att
from data_correction import filtered_studies
import numpy as np
from pprint import pprint
import warnings
warnings.filterwarnings("ignore")


def prefix_lm(model, encoded):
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

    def tokenize_sequence_lm(self, src_rel_token_ids, src_seq, lang=None):
        # mGPT marks word starts with a leading space, so restore the spaces.
        # E11: not for languages written without spaces (zh, ja): their words are concatenated.
        if lang in NO_SPACE_LANGS:
            return super().tokenize_sequence_lm(src_rel_token_ids, src_seq, lang)
        spaced = [word if i == 0 else " " + word for i, word in enumerate(src_seq)]
        return super().tokenize_sequence_lm(src_rel_token_ids, spaced, lang)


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

    def score(self, logits, labels, spans, spaced=True):
        # E11: spaced=False (zh, ja): the text has no word-start markers, so no boundary is
        # moved and WT equals the raw sum over the word's pieces.
        if spans is None or not spans.indices:
            return np.nan
        tokens = labels[:spans.edges[-1]].tolist()
        edge_weights = Counter()
        for word in spans.words:
            start, end = spans.edges[word:word + 2]
            if start == end or end >= len(logits):
                return np.nan
            if not spaced:  # E11
                continue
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


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--session_file", default=None, type=str, required=True,
                        help="session file in json")
    parser.add_argument("--source_table_dir",  default=None, type=str, required=True,
                        help="directory of st tables")
    parser.add_argument("--outputf", default=None, type=str,
                        help="output file")
    parser.add_argument("--src_level", default="token", type=str,
                        help="source segmentation level")
    parser.add_argument("--tgt_level", default="segment", type=str,
                        help="target segmentation level")
    parser.add_argument('--labels',
                        default=['Dur', 'FixS', 'FixT', 'TrtS', 'TrtT'],
                        type=str, nargs='*')
    parser.add_argument("--bsz", default=16, type=int, help="Batch size")
    parser.add_argument("--max", action='store_true', help="use max over heads instead of mean")
    parser.add_argument("--num_workers", default=1, type=int,
                        help="number of workers")
    parser.add_argument("--cpu", action='store_true', help="cpu instead of cuda")
    parser.add_argument("--translation_only", action='store_true', help="use translation data only")
    parser.add_argument("--dummy_attention", action='store_true', help="compute uniform attentional feature")
    parser.add_argument("--normalize", action='store_true', help="normalize attentional feature")
    parser.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--mgpt-model", default="sberbank-ai/mGPT")
    parser.add_argument("--only_tgt_langs", nargs="*", default=None,
                        help="E11: extract only sessions with these target languages (spliced into a full run)")
    args = parser.parse_args()
    if args.max:
        # E2: --max was accepted but never used; refuse it so a command cannot silently change meaning.
        raise SystemExit('--max is not implemented: features are means over heads and layers')

    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.nllb_model, attn_implementation="eager", local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.nllb_model, local_files_only=True)
    if not hasattr(tokenizer, "lang_code_to_id"):
        tokenizer.lang_code_to_id = {
            code: tokenizer.convert_tokens_to_ids(code) for code in lang_code.values()
        }

    tokenizer_lm = GPT2Tokenizer.from_pretrained(args.mgpt_model, local_files_only=True)
    model_lm = GPT2LMHeadModel.from_pretrained(args.mgpt_model, local_files_only=True)

    xentropy = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='sum')
    nlayers, nheads, vocab_sz = model.config.encoder_layers, model.config.encoder_attention_heads, model.config.vocab_size

    device = torch.device("cpu")
    if not args.cpu and torch.cuda.is_available():
        model.cuda()
        model_lm.cuda()
        device = torch.device("cuda")
    model.eval()
    model_lm.eval()
    # E10: NLLB boundaries are word-start pieces plus EOS; mGPT is scored twice,
    # without EOS (primary) and with EOS (sensitivity path).
    nllb_wt = WTScorer(tokenizer, "\u2581", device, include_eos=True, require_first_marker=True)
    mgpt_wt = WTScorer(tokenizer_lm, "\u0120", device)
    mgpt_wt_eos = WTScorer(tokenizer_lm, "\u0120", device, include_eos=True)

    with open(args.session_file, "r", encoding="utf-8") as f:
        corpora_sessions = json.load(f)

    if args.translation_only:
        corpora_sessions = {corpus: [sess for sess in sessions if sess['session_id'].split('_')[1].startswith('T')]
                            for corpus, sessions in corpora_sessions.items()}


    for study, fsess in filtered_studies.items():
        if fsess == "all":
            corpora_sessions = {corpus: [sess for sess in sessions if sess['study'] != study]
                                for corpus, sessions in corpora_sessions.items()}
        else:
            for ses in fsess:
                corpora_sessions = {corpus: [sess for sess in sessions if (sess['study'] != study or sess['session_id'] != ses)]
                                    for corpus, sessions in corpora_sessions.items()}


    if args.only_tgt_langs:  # E11: partial re-extraction, same session order as the full run
        corpora_sessions = {corpus: [sess for sess in sessions if sess['target'] in args.only_tgt_langs]
                            for corpus, sessions in corpora_sessions.items()}

    outf = open(args.outputf, "w", encoding="utf-8")

    header = ["src_lang", "tgt_lang", "study", "session_id", "src_tokens", "tgt_tokens", "src_segid", "tgt_segid",
              "src_token_ids", "tgt_token_ids", "src_posq", "tgt_posq", "xent", "xmi", "src_surp", "tgt_surp"]

    # src_tok2cont_cov (), src_tok2cont_ent, src_cont2tok_cov, src_tok2eos, tgtseq2srctok_cov
    # tgttok2srcseq_var, tgttok2srcseq_ent, tok2eos_xatt, tok2cont_datt_cov, tok2cont_datt_ent

    header += ['x2cont', 'cont2x', 'x_ent', 'x2x', 'x2eos', 'tgtseq2x', 'y2srcseq_ent', 'eos_xatt', 'y2cont', 'y2y', 'y_ent']

    header += args.labels # + src/tgt POS
    # E10: raw subword sums kept for the regression check; *_eos = mGPT with EOS as a boundary.
    header += ['xent_raw', 'xmi_raw', 'src_surp_raw', 'tgt_surp_raw', 'xmi_eos', 'src_surp_eos', 'tgt_surp_eos']
    outf.write('\t'.join(header) + '\n')

    for corpus, sessions in corpora_sessions.items():
        for session in sessions:
            # st tables because there are inconsistencies in ag tables (trados/CREATIVE)
            fname = f"{session['session_id']}.{extension_by_level(args.src_level, args.tgt_level)}"
            src_table_file = os.path.join(args.source_table_dir, corpus, f"{session['study']}-tables", fname)

            if os.path.exists(src_table_file):
                dataset = WTDataset(tokenizer, tokenizer_lm, session, src_table_file, args.labels,
                                    src_level=args.src_level, tgt_level=args.tgt_level)

                dataloader = DataLoader(dataset, args.bsz, collate_fn=dataset.collate_encode_fn,
                                        num_workers=args.num_workers)

                lines = []
                for bid, batch in enumerate(dataloader):
                    with torch.no_grad():
                        if batch is None:
                            continue
                        src_tokens, src_token_ids, tgt_tokens, tgt_token_ids, src_posqs, tgt_posqs, src_segids, tgt_segids,\
                            src_tokenized, tgt_tokenized, src_token_ids_lm, tgt_token_ids_lm, src_tokenized_lm, tgt_tokenized_lm, ys = batch

                        src_tokenized, tgt_tokenized = to_device(src_tokenized, device), to_device(tgt_tokenized, device)
                        src_tokenized_lm, tgt_tokenized_lm = to_device(src_tokenized_lm, device), to_device(tgt_tokenized_lm, device)

                        output = model(input_ids=src_tokenized["input_ids"],
                                       attention_mask=src_tokenized['attention_mask'],
                                       labels=tgt_tokenized["input_ids"], use_cache=False,
                                       output_attentions=True)
                        logits = output.logits

                        # attention: (bsz, nlayers, nheads, tgt_len, src_len)
                        enc_att = torch.cat([layer.unsqueeze(0) for layer in output.encoder_attentions], 0).permute(
                            1, 0, 2, 3, 4)
                        dec_att = torch.cat([layer.unsqueeze(0) for layer in output.decoder_attentions], 0).permute(
                            1, 0, 2, 3, 4)
                        x_att = torch.cat([layer.unsqueeze(0) for layer in output.cross_attentions],
                                          0).permute(1, 0, 2, 3, 4)

                        # lm output
                        src_output_lm = prefix_lm(model_lm, src_tokenized_lm)
                        tgt_output_lm = prefix_lm(model_lm, tgt_tokenized_lm)
                        tgt_oologits = tgt_output_lm.logits
                        src_oologits = src_output_lm.logits


                        for i, (src_ids, src_ids_lm, src_tids_lm, tgt_ids, tgt_tids, tgt_ids_lm, tgt_tids_lm, \
                                src_toks, tgt_toks, src_posq, tgt_posq, src_segid, tgt_segid, \
                                xatt, eatt, datt, logit, src_oologits, tgt_oologit, y) in enumerate(zip(
                            src_token_ids, src_token_ids_lm, src_tokenized_lm["input_ids"], tgt_token_ids, tgt_tokenized["input_ids"],
                            tgt_token_ids_lm, tgt_tokenized_lm["input_ids"], src_tokens, tgt_tokens, src_posqs, tgt_posqs,
                            src_segids, tgt_segids, x_att, enc_att, dec_att, logits, src_oologits, tgt_oologits, ys)):
                            src_spans, src_spans_lm, tgt_spans, tgt_spans_lm = src_ids, src_ids_lm, tgt_ids, tgt_ids_lm
                            src_ids, src_ids_lm = src_spans.indices, src_spans_lm.indices
                            if tgt_ids is not None:
                                tgt_ids, tgt_ids_lm = tgt_spans.indices, tgt_spans_lm.indices
                            src_ids = torch.tensor(src_ids, dtype=torch.long)
                            if tgt_ids is not None:
                                tgt_ids = torch.tensor(tgt_ids, dtype=torch.long)


                            x2cont, cont2x, x_ent, x2x, x2eos, tgtseq2x = \
                                src_seq_att(eatt, xatt, src_ids, dummy=args.dummy_attention, normalize=args.normalize, tgt_mask=tgt_tokenized['attention_mask'][i])

                            y2srcseq_ent, y2eos, y2cont, y2y, y_ent = \
                                tgt_seq_att(xatt, datt, tgt_ids, dummy=args.dummy_attention, normalize=args.normalize, tgt_mask=tgt_tokenized['attention_mask'][i])


                            src_surprisal = xentropy(src_oologits[src_ids_lm], src_tids_lm[src_ids_lm]).item()
                            if args.normalize:
                                src_len = len(src_ids_lm)
                                src_surprisal /= src_len


                            if tgt_ids is not None and tgt_ids.size(0) > 0:
                                # cross entropy loss
                                xent = xentropy(logit[tgt_ids], tgt_tids[tgt_ids]).item()

                                # cross mutual info
                                output_only_xent = xentropy(tgt_oologit[tgt_ids_lm], tgt_tids_lm[tgt_ids_lm]).item()
                                xmi = (output_only_xent - xent)

                                tgt_surprisal = output_only_xent
                                if args.normalize:
                                    tgt_len = tgt_ids.size(0)
                                    xent /= tgt_len
                                    xmi /= tgt_len
                                    tgt_surprisal /= len(tgt_ids_lm)


                            else:
                                xent = np.nan
                                xmi = np.nan
                                tgt_surprisal = np.nan

                            # E10: whitespace-trailing (WT) word surprisal replaces the raw sums.
                            raw = [xent, xmi, src_surprisal, tgt_surprisal]
                            # E11: no word boundaries to move in zh/ja text
                            src_spaced = dataset.src_lang not in NO_SPACE_LANGS
                            tgt_spaced = dataset.tgt_lang not in NO_SPACE_LANGS
                            src_surprisal = mgpt_wt.score(src_oologits, src_tids_lm, src_spans_lm, spaced=src_spaced)
                            src_surp_eos = mgpt_wt_eos.score(src_oologits, src_tids_lm, src_spans_lm, spaced=src_spaced)
                            if args.normalize:
                                src_surprisal /= len(src_ids_lm)
                                src_surp_eos /= len(src_ids_lm)
                            if tgt_ids is not None and tgt_ids.size(0) > 0:
                                xent = nllb_wt.score(logit, tgt_tids, tgt_spans, spaced=tgt_spaced)
                                tgt_surprisal = mgpt_wt.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm, spaced=tgt_spaced)
                                tgt_surp_eos = mgpt_wt_eos.score(tgt_oologit, tgt_tids_lm, tgt_spans_lm, spaced=tgt_spaced)
                                xmi, xmi_eos = tgt_surprisal - xent, tgt_surp_eos - xent
                                if args.normalize:
                                    xent /= tgt_len
                                    xmi /= tgt_len
                                    xmi_eos /= tgt_len
                                    tgt_surprisal /= len(tgt_ids_lm)
                                    tgt_surp_eos /= len(tgt_ids_lm)
                            else:
                                xmi_eos = tgt_surp_eos = np.nan

                            str_src_ids = '+'.join(list(map(str, src_ids.tolist())))
                            str_tgt_ids = '+'.join(list(map(str, tgt_ids.tolist()))) if tgt_ids is not None else "nan"
                            line = [dataset.src_lang, dataset.tgt_lang, session['study'], session['session_id'], src_toks, tgt_toks,
                                    str(src_segid), str(tgt_segid), str_src_ids, str_tgt_ids, str(src_posq), str(tgt_posq),
                                    str(xent), str(xmi), str(src_surprisal), str(tgt_surprisal)]

                            line += [str(val.item()) for val in [x2cont, cont2x, x_ent, x2x, x2eos, tgtseq2x, y2srcseq_ent,
                                                                 y2eos, y2cont, y2y, y_ent]]

                            line += list(map(str, y.tolist()))
                            line += [str(val) for val in raw + [xmi_eos, src_surp_eos, tgt_surp_eos]]
                            lines.append('\t'.join(line))

                outf.write('\n'.join(lines) + '\n')
    outf.close()

if __name__ == "__main__":
    main()



