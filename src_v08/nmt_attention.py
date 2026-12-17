import argparse
import os, json, copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer
from data_util import LineByLineCRITTDatasetByNLLBmGPT, to_device, lang_code, extension_by_level
from attention_util import dummy_attention_by_batch, src_seq_att, tgt_seq_att
from data_correction import filtered_studies
import numpy as np
from pprint import pprint
import warnings
warnings.filterwarnings("ignore")


def prefix_lm(model, encoded):
    ids, mask = encoded['input_ids'], encoded['attention_mask']
    bos_id = model.config.bos_token_id
    if bos_id is None:
        raise ValueError('The frozen mGPT configuration has no BOS token')
    bos = ids.new_full((ids.size(0), 1), bos_id)
    shifted = torch.cat((bos, ids[:, :-1]), dim=1)
    shifted_mask = torch.cat((mask.new_ones((mask.size(0), 1)), mask[:, :-1]), dim=1)
    return model(input_ids=shifted, attention_mask=shifted_mask, use_cache=False)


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
    args = parser.parse_args()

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


    outf = open(args.outputf, "w", encoding="utf-8")

    header = ["src_lang", "tgt_lang", "study", "session_id", "src_tokens", "tgt_tokens", "src_segid", "tgt_segid",
              "src_token_ids", "tgt_token_ids", "src_posq", "tgt_posq", "xent", "xmi", "src_surp", "tgt_surp"]

    # src_tok2cont_cov (), src_tok2cont_ent, src_cont2tok_cov, src_tok2eos, tgtseq2srctok_cov
    # tgttok2srcseq_var, tgttok2srcseq_ent, tok2eos_xatt, tok2cont_datt_cov, tok2cont_datt_ent

    header += ['x2cont', 'cont2x', 'x_ent', 'x2x', 'x2eos', 'tgtseq2x', 'y2srcseq_ent', 'eos_xatt', 'y2cont', 'y2y', 'y_ent']

    header += args.labels # + src/tgt POS
    outf.write('\t'.join(header) + '\n')

    for corpus, sessions in corpora_sessions.items():
        for session in sessions:
            # st tables because there are inconsistencies in ag tables (trados/CREATIVE)
            fname = f"{session['session_id']}.{extension_by_level(args.src_level, args.tgt_level)}"
            src_table_file = os.path.join(args.source_table_dir, corpus, f"{session['study']}-tables", fname)

            if os.path.exists(src_table_file):
                dataset = LineByLineCRITTDatasetByNLLBmGPT(tokenizer, tokenizer_lm, session, src_table_file, args.labels,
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

                            str_src_ids = '+'.join(list(map(str, src_ids.tolist())))
                            str_tgt_ids = '+'.join(list(map(str, tgt_ids.tolist()))) if tgt_ids is not None else "nan"
                            line = [dataset.src_lang, dataset.tgt_lang, session['study'], session['session_id'], src_toks, tgt_toks,
                                    str(src_segid), str(tgt_segid), str_src_ids, str_tgt_ids, str(src_posq), str(tgt_posq),
                                    str(xent), str(xmi), str(src_surprisal), str(tgt_surprisal)]

                            line += [str(val.item()) for val in [x2cont, cont2x, x_ent, x2x, x2eos, tgtseq2x, y2srcseq_ent,
                                                                 y2eos, y2cont, y2y, y_ent]]

                            line += list(map(str, y.tolist()))
                            lines.append('\t'.join(line))

                outf.write('\n'.join(lines) + '\n')
    outf.close()

if __name__ == "__main__":
    main()



