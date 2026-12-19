# 7 Results of the DEBUG pipeline, with diagnostics of patch E11

This report compares the authors' analysis (AUTHOR) with the debugged pipeline (DEBUG). DEBUG uses the V11 features, in which zh/ja target words are encoded without an artificial word-start marker (E11). It screens language pairs over the ten folds pooled (N3), so six pairs are analysed separately instead of the paper's four, and each sample has 742 planned comparisons. AUTHOR uses the authors' published features and notebook with execution patches only, 530 comparisons. Paired analyses keep the authors' row identities; full analyses add the recovered eligible rows. All 1,484 DEBUG comparisons were complete and eligible.

To show what E11 changes, several sections compare DEBUG with a control condition, labelled V10 in the tables: the same pipeline without E11. The control's main runs analyse only the paper's four language pairs separately (530 comparisons per sample).

Our primary criterion is a positive held-out log-density gain with BH q < .05 across the 742 planned tests of each sample (19,999 source-sentence sign flips). AUTHOR keeps the notebook's row-level permutation test; its source-group test is reported alongside. Nothing was refitted locally.

## Reasons for E10, E11, N1 and N3

E10 and E11 change how features are defined; N1 and N3 change analysis rules. None of them repairs an execution error in the authors' code, except the fold split inside N3. The reasons are as follows.

**E10: word surprisal with whitespace-trailing (WT) decoding.** The NLLB and mGPT tokenizers attach the space to the start of the next word (`▁`, `Ġ`). The authors compute a word's surprisal as the sum over its subwords. The probability that the word ends here, followed by a space, is then not charged to this word but to the first subword of the next one, and word probabilities can sum to more than one (Oh & Schuler, 2024, Theorem 1). In "I was a mat in", for example, the model expects "ron" after "mat", and part of the unlikeliness of "mat" lands on "in". In eye tracking, readers see parafoveally where the next word begins, so TrtS and TrtT should be compared with a surprisal that charges the word boundary to the current word. WT moves the probability of each word's leading space to the previous word (Oh & Schuler, 2024, Equation 5; Pimentel & Meister, 2024, propose the same correction); the model is not changed. With NLLB-600M, "mat" and "matron" get 14.49 and 14.83 bits as subword sums and 20.49 and 14.96 bits with WT, the same reversal as for GPT-2 in Figure 1 of Oh & Schuler. WT is used because it gives the correct word probability, not for a better fit: Oh & Schuler found poorer fits to naturalistic reading times with WT, Pimentel & Meister small but consistent gains.

**E11: no artificial word boundaries in zh/ja target text.** The authors call the NLLB tokenizer separately for each CRITT word, so every word gets a `▁`. Chinese and Japanese are written without spaces, so these boundaries are artificial. E11 keeps `▁` only at the start of the sentence, and adds no spaces to the mGPT input. Oh & Schuler (2024) also note that the whitespace problem may not carry over to languages written without spaces: zh/ja have no boundary to move, so their WT value equals the subword sum.

**N1: `y_ent` is left missing, not set to 0.** Of the 2,984 rows of the V11 segment-token features where `y_ent` is missing, 2,983 have a target unit that is the first word of the sentence and a single subword (at the token-segment grain, all 2,217); the remaining one is a ja word in mid-sentence. For these first words, the decoder can attend to one position only, so both the entropy and the uniform entropy that normalises it are 0, and their ratio is undefined; the authors' comment that the first token's entropy is always 0 refers to the entropy before normalisation. Setting it to 0 gives these rows the extreme value "fully concentrated attention", which no other row has, so the value only marks the start of the sentence. DEBUG keeps the rows missing and fits and scores each reference model on the same rows as its feature model; otherwise the held-out gain would mix the feature's effect with the difference between two samples.

**N3: language pairs screened over the ten folds pooled.** The authors' folds take ⌊n/10⌋ source sentences each, so the remainder enters no test fold (1 of their 281 sentence IDs; 9 of the 269 corrected source groups). This is a coding error, which DEBUG fixes with `np.array_split`. Their screen then requires more than 100 test rows in every fold. That rule is not an error, but on the corrected folds its outcome depends on the random fold draw rather than on how much data a pair has: en-de has a fold with 82 test rows, and en-da in paired one with 10, so both would be dropped. The source-group test pools the ten folds anyway, so DEBUG screens on the pooled count (more than 10 × 100 test rows, and more than 500 training rows in every fold). This is a change of rule: six pairs are analysed separately instead of the paper's four, and only those four per-pair results can be compared with the paper directly.

## 7.1 Surprisal and Attentional Features

Source reading is predicted most consistently by `x2cont`, at both levels and in both samples: Δllh = 0.009965, q = 0.00173 (word) and Δllh = 0.014671, q = 0.001 (segment) in paired; Δllh = 0.009415, q = 0.00124 and Δllh = 0.013427, q = 0.0007 in full. Monolingual surprisal also predicts source-word reading (Δllh = 0.003393, q = 0.0486 paired; Δllh = 0.003124, q = 0.0265 full); in paired this result is not robust to the zh-source repair (q = 0.0593 after it; see the sensitivity analysis). `tgtseq2x` passes in full only in the control.

Target reading differs most from the control. `y2cont` predicts word reading in both samples (Δllh = 0.001821, q = 0.0161 paired; Δllh = 0.001288, q = 0.0186 full). No single predictor passes at the segment level. In the control, `y2cont` passed in paired and MT surprisal in both samples; in DEBUG neither does (MT surprisal: Δllh = 0.000120, q = 0.552 paired; Δllh = 0.000967, q = 0.0757 full). Monolingual surprisal for target words narrowly misses the criterion in full (Δllh = 0.001508, q = 0.0511) and also does not pass in paired (Δllh = 0.001698, q = 0.0724).

Production duration gives the same picture as in the control. MT surprisal has the largest single-predictor mean gain in all four settings: Δllh = 0.005286, q = 0.001 and Δllh = 0.009494, q = 0.001 in paired (word, segment); Δllh = 0.004931, q = 0.0007 and Δllh = 0.008794, q = 0.0007 in full. `y2cont` also passes in all four settings.

### Single predictors passing the primary criterion (pooled, vs controls)

| case | paired | full |
|---|---|---|
| src_token_TrtS | x2cont, mgpt_lim | x2cont, mgpt_lim |
| src_segment_TrtS | x2cont | x2cont |
| tgt_token_TrtT | y2cont | y2cont |
| tgt_segment_TrtT | None | None |
| tgt_token_Dur | nllb_lim, y2cont | nllb_lim, y2cont |
| tgt_segment_Dur | nllb_lim, y2cont, y_ent | nllb_lim, y2cont, y_ent |

### Figure 2 numerical anchors: paired

| case | predictor | delta_llh | BH_q | N | low | high |
|---|---|---|---|---|---|---|
| src_token_TrtS | x2cont | 0.00996483 | 0.00172558 | 39600 | 0.00540369 | 0.0146333 |
| src_segment_TrtS | x2cont | 0.0146711 | 0.0010027 | 29271 | 0.00871154 | 0.0203095 |
| tgt_token_TrtT | y2cont | 0.00182073 | 0.0161304 | 38523 | 0.00074502 | 0.00285241 |
| tgt_segment_TrtT | mgpt_lim | 0.000900649 | 0.253912 | 29123 | -0.000352648 | 0.00225354 |
| tgt_token_Dur | nllb_lim | 0.00528632 | 0.0010027 | 66628 | 0.00380007 | 0.0067036 |
| tgt_segment_Dur | nllb_lim | 0.00949449 | 0.0010027 | 52882 | 0.00758139 | 0.0113782 |

### Figure 2 numerical anchors: full

| case | predictor | delta_llh | BH_q | N | low | high |
|---|---|---|---|---|---|---|
| src_token_TrtS | x2cont | 0.00941507 | 0.00123667 | 53774 | 0.00524073 | 0.0139113 |
| src_segment_TrtS | x2cont | 0.0134267 | 0.0007 | 40387 | 0.00839982 | 0.018711 |
| tgt_token_TrtT | mgpt_lim | 0.0015081 | 0.0511046 | 53650 | 0.000195708 | 0.00302934 |
| tgt_segment_TrtT | nllb_lim | 0.00096749 | 0.0756925 | 39900 | 3.61602e-05 | 0.00196815 |
| tgt_token_Dur | nllb_lim | 0.00493105 | 0.0007 | 77167 | 0.00350218 | 0.00622139 |
| tgt_segment_Dur | nllb_lim | 0.00879401 | 0.0007 | 61904 | 0.00692085 | 0.0106211 |

### Positive BH-significant comparisons per scope

These counts include single and combined models and are not independent replications.

| scope | full | paired |
|---|---|---|
| all | 36 | 32 |
| da-en | 12 | 12 |
| en-da | 26 | 12 |
| en-de | 9 | 9 |
| en-es | 15 | 14 |
| en-hi | 29 | 28 |
| en-zh | 21 | 17 |

## 7.2 Attention is Supplementary to Surprisal

`x2cont` adds to monolingual surprisal for source reading at both levels in both samples; in full the increments are Δllh = 0.006735, q = 0.00124 (word) and Δllh = 0.010985, q = 0.0007 (segment). For production duration, `y2cont` adds to MT surprisal at both levels in both samples, and `y_ent` at the segment level. For target reading, `y2cont` adds to MT surprisal for words in both samples, but not for segments in paired, unlike in the control (Δllh = 0.000698, q = 0.136).

### Features with a positive corrected increment beyond surprisal

| case | paired | full |
|---|---|---|
| src_token_TrtS | x2cont | x_ent, x2cont |
| src_segment_TrtS | x2cont | x2cont |
| tgt_token_TrtT | y2cont | y2cont |
| tgt_segment_TrtT | None | None |
| tgt_token_Dur | y2cont | y2cont, y2y |
| tgt_segment_Dur | y2cont, y_ent | y2cont, y_ent |

## 7.3 Predictor Coefficients

Figure 5 shows the direction of each association. In full, the `x2cont` coefficients were -1.9172 (word) and -2.1576 (segment): more context-directed encoder attention went with shorter source reading after the controls. MT-surprisal coefficients for production duration were positive (0.0472 and 0.0733). Decoder-context attention and decoder entropy had negative duration coefficients; decoder self-attention had positive ones. All these directions are the same in the control.

Coefficients are in the original predictor units, so their sizes cannot be compared across features. Figure 5 shows fold means with one between-fold SD. The training folds overlap heavily, so these whiskers are not population confidence intervals. A visible coefficient does not by itself establish out-of-sample predictive value.

## DEBUG against the control (V10 → V11)

On the 530 comparisons that DEBUG shares with the control, significant counts fall from 108 in the control to 98 in DEBUG in paired (10 lost, 0 gained) and from 132 to 121 in full (12 lost, 1 gained). With the two language pairs that only DEBUG analyses separately, the totals are 124 and 148 of 742. Of the changed classifications, 4 (paired) and 1 (full) have exactly the same gain in both: only the BH ranking moved. 4 of the changed comparisons would pass in DEBUG if BH were run over the 530 shared comparisons only.

| sample | case | scope | model | reference | mean_delta_llh_v10 | mean_delta_llh_v11 | q_bh_v10 | q_bh_v11 | q_bh_v11_530_family | significant_v10 | significant_v11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paired | tgt_segment_TrtT | all | nllb_lim | control | 0.000895762 | 0.000119769 | 0.0271235 | 0.552151 | 0.555072 | True | False |
| paired | tgt_segment_TrtT | all | y2cont | control | 0.00156988 | 0.000750886 | 0.0347634 | 0.115937 | 0.110417 | True | False |
| paired | tgt_segment_TrtT | all | nllb_lim+y2cont | control | 0.00234912 | 0.000834288 | 0.00471111 | 0.0803424 | 0.0722125 | True | False |
| paired | tgt_segment_TrtT | all | nllb_lim+y2cont | nllb_lim | 0.00152104 | 0.000697785 | 0.0355155 | 0.135713 | 0.126412 | True | False |
| paired | tgt_segment_TrtT | all | nllb_lim+y_ent | control | 0.00154549 | 0.000339714 | 0.0169426 | 0.435024 | 0.428751 | True | False |
| paired | tgt_token_Dur | all | nllb_lim+y2y | nllb_lim | 0.00165326 | 0.00149945 | 0.0349574 | 0.0606599 | 0.0554766 | True | False |
| paired | src_segment_TrtS | en-da | x2cont | control | 0.0088114 | 0.0088114 | 0.0482944 | 0.0565195 | 0.0511634 | True | False |
| paired | tgt_segment_TrtT | en-da | nllb_lim+y2y | control | 0.00655937 | 0.00655937 | 0.0488287 | 0.0572318 | 0.051701 | True | False |
| paired | tgt_segment_Dur | en-hi | nllb_lim+y2cont | nllb_lim | 0.00669482 | 0.00669482 | 0.04475 | 0.0527056 | 0.047435 | True | False |
| paired | src_segment_TrtS | en-zh | mgpt_lim+x2cont | control | 0.0076282 | 0.0076282 | 0.0446714 | 0.0525336 | 0.0473788 | True | False |
| full | src_token_TrtS | all | tgtseq2x | control | 0.00273409 | 0.00219033 | 0.0458654 | 0.0984939 | 0.090585 | True | False |
| full | src_token_TrtS | all | mgpt_lim+x2eos | control | 0.00491409 | 0.00491409 | 0.0489848 | 0.0584026 | 0.0521452 | True | False |
| full | tgt_token_TrtT | all | mgpt_lim | control | 0.00229572 | 0.0015081 | 0.0355542 | 0.0511046 | 0.044813 | True | False |
| full | tgt_token_TrtT | all | nllb_lim+y_ent | control | 0.000590882 | 0.000138328 | 0.0407852 | 0.428188 | 0.416605 | True | False |
| full | tgt_segment_TrtT | all | nllb_lim | control | 0.00177012 | 0.00096749 | 0.00056383 | 0.0756925 | 0.0681703 | True | False |
| full | tgt_segment_TrtT | all | nllb_lim+y2srcseq_ent | control | 0.00164468 | 0.000866822 | 0.020405 | 0.235233 | 0.221125 | True | False |
| full | tgt_segment_TrtT | all | nllb_lim+y2y | control | 0.00166844 | 0.000825288 | 0.00366923 | 0.16695 | 0.15635 | True | False |
| full | tgt_segment_TrtT | all | nllb_lim+y_ent | control | 0.00217597 | 0.00104478 | 0.00056383 | 0.0507033 | 0.0445287 | True | False |
| full | tgt_token_Dur | all | mgpt_lim | control | 0.00154156 | 0.00145382 | 0.039432 | 0.0604064 | 0.053848 | True | False |
| full | tgt_token_Dur | all | y2y | control | 0.00150609 | 0.00130506 | 0.0396457 | 0.0722006 | 0.0647556 | True | False |
| full | tgt_token_Dur | all | y_ent | control | 0.000749768 | 0.000647682 | 0.048145 | 0.0754942 | 0.0677007 | True | False |
| full | tgt_token_Dur | all | nllb_lim+y_ent | nllb_lim | 0.000771428 | 0.00060506 | 0.0319828 | 0.0777835 | 0.0701583 | True | False |
| full | tgt_token_TrtT | en-zh | mgpt_lim | control | 0.00359023 | 0.00205837 | 0.0559664 | 0.0426255 | 0.0373304 | False | True |

## ja/zh diagnostic: why the pooled MT-surprisal effect on target reading is weaker with E11

E11 changed three things for zh/ja at once: the surprisal values, the attention features and the length control `tgt_seg_len`, which counts NLLB pieces. The diagnostic refitted the pooled target-side models under five conditions, with the same folds as the main runs:

- `zh_only`, `ja_only`: V10 with only the zh or only the ja rows taken from V11.
- `v10len`: V11 with the V10 length control.
- `v10_noja`, `v11_noja`: ja left out of training and test.

All fits converged. The V10 and V11 columns equal the main runs exactly. The p values are one-sided source-sentence tests **without** multiplicity correction. Differences between conditions were tested afterwards on the same held-out rows (two-sided source-sentence sign flips). Their q values are BH-adjusted over the 312 contrasts of a sample and are exploratory.

### `nllb_lim` for TrtT, pooled, vs controls

| condition | paired token | paired segment | full token | full segment |
|---|---|---|---|---|
| V10 | 0.000235 (p = 0.105) | 0.000896 (p = 0.00435) | 0.000575 (p = 0.0157) | 0.001770 (p = 5e-05) |
| zh_only | 0.000066 (p = 0.348) | 0.000431 (p = 0.0643) | 0.000451 (p = 0.0411) | 0.001435 (p = 0.0024) |
| ja_only | 0.000000 (p = 0.496) | 0.000453 (p = 0.06) | 0.000265 (p = 0.0757) | 0.001246 (p = 0.00325) |
| v10len | -0.000087 (p = 0.977) | 0.000078 (p = 0.355) | 0.000083 (p = 0.291) | 0.000753 (p = 0.0307) |
| V11 | -0.000072 (p = 0.825) | 0.000120 (p = 0.311) | 0.000177 (p = 0.173) | 0.000967 (p = 0.0177) |
| v10_noja | 0.000682 (p = 0.00915) | 0.001356 (p = 0.00155) | 0.001160 (p = 0.00065) | 0.002395 (p = 5e-05) |
| v11_noja | 0.000319 (p = 0.103) | 0.000609 (p = 0.0367) | 0.000870 (p = 0.007) | 0.001804 (p = 0.001) |

1. **The length control is not the cause.** Restoring the V10 length control does not restore the effect. In full segments, the V11 control even gives a slightly larger gain (+0.000215, q = 0.03).
2. **Both languages contribute.** Replacing only zh or only ja lowers the gain in every setting. The two drops are of similar size in paired (segments: -0.000465 for zh, -0.000443 for ja). In full, ja has the larger effect (segments: -0.000335 for zh, -0.000524 for ja). The drops do not add up exactly. After correction, both drops pass for paired segments (zh q = 0.008; ja q = 0.019), and only the ja drop passes for full segments (q = 0.011). None passes for words. The two languages were not tested against each other. The total drop passes for segments in both samples (q = 0.0019 paired; q = 0.0074 full), but not for words.
3. **The drop arises mainly through the shared slope.** The pooled model has one surprisal slope for all languages. In paired segments it falls from 0.0251 to 0.0103. Of the total change of -0.000776, -0.000730 falls on languages whose features did not change. In full, these languages account for 55% (word) and 57% (segment) of the change.
4. **ja lowers the pooled effect in V10 as well.** Without ja the gain is larger, but it still falls from V10 to V11; that part comes from zh. Leaving out ja was decided after seeing the results and should be reported as a sensitivity analysis.
5. **The effect persists in two of the six language pairs.** en-hi passes at both levels in both samples; en-da passes at the segment level in both samples and at the word level in full. Their gains are identical in V10 and V11, because they contain no zh/ja rows. da-en, en-de, en-es and en-zh do not pass.

### Change in gain from V10 to V11 by target language: `nllb_lim`, TrtT

Contributions add up to the change of the pooled mean.

| sample | level | ja | zh | other languages | total |
|---|---|---|---|---|---|
| paired | token | 9.85694e-05 | 2.87127e-05 | -0.00043452 | -0.000307238 |
| paired | segment | -6.90823e-05 | 2.32485e-05 | -0.00073016 | -0.000775993 |
| full | token | -6.66658e-05 | -0.000111772 | -0.000218707 | -0.000397145 |
| full | segment | -0.00022117 | -0.000124198 | -0.000457258 | -0.000802627 |

### `nllb_lim` for TrtT within language pairs (V11)

| sample | case | scope | mean_delta_llh | BH_q | N |
|---|---|---|---|---|---|
| paired | tgt_token_TrtT | da-en | 0.00202027 | 0.396563 | 4177 |
| paired | tgt_segment_TrtT | da-en | 0.00214985 | 0.34518 | 3493 |
| paired | tgt_token_TrtT | en-da | 0.00235519 | 0.161827 | 5320 |
| paired | tgt_segment_TrtT | en-da | 0.00687637 | 0.0307293 | 4203 |
| paired | tgt_token_TrtT | en-de | -0.000412783 | 0.996676 | 3956 |
| paired | tgt_segment_TrtT | en-de | -0.000305539 | 0.910636 | 3243 |
| paired | tgt_token_TrtT | en-es | 0.00023524 | 0.567963 | 4020 |
| paired | tgt_segment_TrtT | en-es | 0.000913694 | 0.375667 | 3330 |
| paired | tgt_token_TrtT | en-hi | 0.00587959 | 0.00236809 | 4828 |
| paired | tgt_segment_TrtT | en-hi | 0.0113709 | 0.00628814 | 2851 |
| paired | tgt_token_TrtT | en-zh | -6.61215e-06 | 0.757083 | 7934 |
| paired | tgt_segment_TrtT | en-zh | -9.36567e-05 | 0.989052 | 5922 |
| full | tgt_token_TrtT | da-en | 0.00202027 | 0.362319 | 4177 |
| full | tgt_segment_TrtT | da-en | 0.00214985 | 0.31438 | 3493 |
| full | tgt_token_TrtT | en-da | 0.00212823 | 0.0465021 | 12582 |
| full | tgt_segment_TrtT | en-da | 0.00446284 | 0.0131494 | 10314 |
| full | tgt_token_TrtT | en-de | -0.000428043 | 0.99965 | 3964 |
| full | tgt_segment_TrtT | en-de | -0.000328384 | 0.904112 | 3250 |
| full | tgt_token_TrtT | en-es | 0.000318087 | 0.465592 | 4085 |
| full | tgt_segment_TrtT | en-es | 0.00123613 | 0.239862 | 3375 |
| full | tgt_token_TrtT | en-hi | 0.0060427 | 0.00285385 | 4974 |
| full | tgt_segment_TrtT | en-hi | 0.0112358 | 0.00566806 | 2932 |
| full | tgt_token_TrtT | en-zh | 0.000466162 | 0.287315 | 13309 |
| full | tgt_segment_TrtT | en-zh | 0.00150568 | 0.139691 | 10374 |

Monolingual surprisal (`mgpt_lim`) behaves differently. In paired, its drop comes mainly from the ja rows themselves, and the length control explains part of it. In full, zh contributes as well.

| condition | paired token | paired segment | full token | full segment |
|---|---|---|---|---|
| V10 | 0.002538 (p = 0.0142) | 0.001391 (p = 0.0538) | 0.002296 (p = 0.00805) | 0.001395 (p = 0.0408) |
| zh_only | 0.002421 (p = 0.0114) | 0.001238 (p = 0.0598) | 0.001930 (p = 0.0096) | 0.001001 (p = 0.0669) |
| ja_only | 0.001800 (p = 0.017) | 0.001087 (p = 0.0669) | 0.001810 (p = 0.00865) | 0.001213 (p = 0.0462) |
| v10len | 0.002277 (p = 0.004) | 0.001211 (p = 0.0491) | 0.001895 (p = 0.00405) | 0.001003 (p = 0.0584) |
| V11 | 0.001698 (p = 0.0143) | 0.000901 (p = 0.0852) | 0.001508 (p = 0.0104) | 0.000816 (p = 0.0814) |
| v10_noja | 0.001887 (p = 0.0143) | 0.001291 (p = 0.0493) | 0.001783 (p = 0.00985) | 0.001319 (p = 0.0404) |
| v11_noja | 0.001760 (p = 0.012) | 0.001138 (p = 0.056) | 0.001424 (p = 0.013) | 0.000926 (p = 0.0663) |

| sample | level | ja | zh | other languages | total |
|---|---|---|---|---|---|
| paired | token | -0.000788303 | -4.52377e-05 | -6.93392e-06 | -0.000840474 |
| paired | segment | -0.000369405 | -9.88542e-05 | -2.19195e-05 | -0.000490179 |
| full | token | -0.000515117 | -0.000308695 | 3.61935e-05 | -0.000787619 |
| full | segment | -0.00023117 | -0.000404599 | 5.72752e-05 | -0.000578493 |

**Interpretation.** These results do not show that MT surprisal is unrelated to target reading. The association differs between languages, and a pooled model with one slope hides it. The language-pair results should carry the conclusion, with the pooled result as a supplement.

**Averaging per subword.** `nllb_lim` is the mean surprisal per NLLB piece. E11 gives zh/ja words fewer pieces, so the divisor changed together with the surprisal. At word level:

| tgt_lang | version | rows | subwords | xent_mean_per_subword | xent_sum |
|---|---|---|---|---|---|
| ja | V10 | 11950 | 1.51715 | 3.06423 | 4.63446 |
| zh | V10 | 22103 | 1.86893 | 3.4073 | 5.85097 |
| ja | V11 | 11950 | 1.16544 | 4.5377 | 5.02828 |
| zh | V11 | 22103 | 1.36493 | 3.09691 | 3.87189 |

The next section tests whether this matters.

## Sum check: does averaging per subword explain the drop?

The check replaces both surprisal columns by the word's sum, in all languages, and refits the target-side models with the same folds (720 tasks; all fits converged). `v10sum` and `v11sum` use the sums of V10 and V11. `v11sum_v10len` uses the V11 sums with the V10 length control. The idea: if the divisor causes the drop from V10 to V11, the drop should disappear with sums.

**Short answer: the check does not decide this question.** The four primary tests are positive. But MT surprisal as a sum shows no reliable gain for target reading in V10 or in V11, so there is no effect that could drop.

### Primary tests (fixed before the run; Holm over four tests)

`difference` is (v11sum − v10sum) − (V11 − V10). A positive value means that the drop is smaller with sums than with means. The last four columns give the two checks needed to read it, with unadjusted p values.

| sample | level | difference | ci_low | ci_high | p | p_holm | E11_sum | E11_sum_p | sum_vs_mean_V10 | sum_vs_mean_V10_p |
|---|---|---|---|---|---|---|---|---|---|---|
| paired | token | 0.000291673 | 3.52097e-05 | 0.000559284 | 0.0296 | 0.0296 | -1.55646e-05 | 0.7055 | -0.000286816 | 0.05975 |
| paired | segment | 0.000751883 | 0.000394271 | 0.00112625 | 0.0002 | 0.0008 | -2.41101e-05 | 0.8574 | -0.000876695 | 0.0029 |
| full | token | 0.000323621 | 0.000127752 | 0.000520687 | 0.00305 | 0.00915 | -7.35238e-05 | 0.41575 | -0.000418084 | 0.0035 |
| full | segment | 0.000498989 | 0.000146676 | 0.000821264 | 0.0126 | 0.0252 | -0.000303637 | 0.03 | -0.00149372 | 5e-05 |

### `nllb_lim` for TrtT, pooled, vs controls: means and sums

One-sided source-sentence p, without multiplicity correction.

| condition | paired token | paired segment | full token | full segment |
|---|---|---|---|---|
| V10 | 0.000235 (p = 0.105) | 0.000896 (p = 0.00435) | 0.000575 (p = 0.0157) | 0.001770 (p = 5e-05) |
| V11 | -0.000072 (p = 0.825) | 0.000120 (p = 0.311) | 0.000177 (p = 0.173) | 0.000967 (p = 0.0177) |
| v10sum | -0.000052 (p = 0.857) | 0.000019 (p = 0.375) | 0.000156 (p = 0.166) | 0.000276 (p = 0.0812) |
| v11sum | -0.000067 (p = 0.891) | -0.000005 (p = 0.531) | 0.000083 (p = 0.29) | -0.000027 (p = 0.595) |
| v11sum_v10len | 0.000020 (p = 0.442) | -0.000013 (p = 0.538) | 0.000225 (p = 0.12) | 0.000180 (p = 0.218) |

1. **The primary contrast is positive in all four settings** (Holm p ≤ 0.030).
2. **The sums have nothing to lose.** In V10 their gains are -0.000052 (word) and 0.000019 (segment) in paired, and 0.000156 and 0.000276 in full. None has p < .05. All are below the gains of the mean; the difference has p < .05 in three settings and p = 0.06 for paired words. Without an effect of the sums, the contrast mostly restates the drop of the mean (for paired segments 0.000752 against a drop of 0.000776).
3. **For full segments, some drop remains with sums** (-0.000304, 95% interval [-0.000602, -0.000031], unadjusted p = 0.03).

**Reading against the fixed rule.** The rule said that a positive contrast with `E11_sum` near 0 points to the divisor. Taken literally, three of the four settings meet it. The rule also asked whether the sums change the V10 effect, but listed that check only for unclear outcomes. The check fails here, so we do not draw the conclusion. This is more cautious than the literal rule and was decided after seeing the results.

### What the check does show (exploratory)

- **The pooled association of MT surprisal with target reading depends on averaging per subword.** The same holds in the two language pairs that carry the effect. For segments, the sum gives smaller gains than the mean in en-hi (-0.006722, q = 0.008 paired; -0.006636, q = 0.006 full) and in en-da (-0.005854, q = 0.008; -0.003214, q = 0.0015). These pairs contain no zh/ja rows, so this is independent of E11.
- **The finding for production duration does not depend on the choice.** MT surprisal also predicts duration as a sum (V11, paired: 0.002272 word, 0.000994 segment; p < .01 in all four settings). The mean gives clearly larger gains (0.005286 and 0.009494).
- **Monolingual surprisal shows the opposite pattern.** Its sum gives larger gains than its mean for target reading and for duration, at both levels and in both samples (all q < .05). For target reading, its drop from V10 to V11 is larger with sums, and it no longer passes correction once the V10 length control is restored.
- **The sum carries word length.** It clearly correlates with the number of NLLB pieces (r = 0.29 to 0.76); the mean does so only weakly (|r| ≤ 0.15; second table below). The length control counts NLLB pieces, not mGPT pieces. The larger gains of the monolingual sum may therefore partly reflect word length that the control misses. This was not tested.

### `mgpt_lim` for TrtT, pooled, vs controls: means and sums

| condition | paired token | paired segment | full token | full segment |
|---|---|---|---|---|
| V10 | 0.002538 (p = 0.0142) | 0.001391 (p = 0.0538) | 0.002296 (p = 0.00805) | 0.001395 (p = 0.0408) |
| V11 | 0.001698 (p = 0.0143) | 0.000901 (p = 0.0852) | 0.001508 (p = 0.0104) | 0.000816 (p = 0.0814) |
| v10sum | 0.008123 (p = 5e-05) | 0.005783 (p = 0.00115) | 0.007121 (p = 0.0001) | 0.005512 (p = 0.0008) |
| v11sum | 0.005498 (p = 0.0001) | 0.002971 (p = 0.007) | 0.004923 (p = 0.00015) | 0.003077 (p = 0.0042) |
| v11sum_v10len | 0.007269 (p = 5e-05) | 0.004797 (p = 0.00035) | 0.006371 (p = 0.0001) | 0.004629 (p = 0.0005) |

### Pearson r of surprisal with the number of NLLB pieces (rows with TrtT ≥ 20 ms)

| version | level | rows | nllb_mean | nllb_sum | mgpt_mean | mgpt_sum |
|---|---|---|---|---|---|---|
| V10 | token | 53649 | 0.0169088 | 0.41679 | -0.024265 | 0.415038 |
| V10 | segment | 55848 | 0.154278 | 0.757291 | -0.140967 | 0.67819 |
| V11 | token | 53649 | -0.0919416 | 0.287453 | -0.00753969 | 0.459825 |
| V11 | segment | 55848 | 0.154307 | 0.741494 | -0.0776161 | 0.730265 |

### Mean and sum within language pairs (V11, `nllb_lim`, TrtT)

| sample | level | scope | gain_mean | gain_sum | difference | ci_low | ci_high | p | q | n |
|---|---|---|---|---|---|---|---|---|---|---|
| paired | token | en-da | 0.00235519 | 0.00110218 | -0.00125301 | -0.00239994 | -0.00010282 | 0.0375 | 0.151948 | 5320 |
| paired | token | en-de | -0.000412783 | -0.000594338 | -0.000181555 | -0.00077355 | 0.000475801 | 0.5629 | 1 | 3956 |
| paired | token | en-es | 0.00023524 | 0.000196194 | -3.9046e-05 | -0.000403372 | 0.000328323 | 0.8293 | 1 | 4020 |
| paired | token | en-hi | 0.00587959 | 0.00372844 | -0.00215115 | -0.00396993 | -0.000418131 | 0.02415 | 0.106124 | 4828 |
| paired | token | en-zh | -6.61215e-06 | -5.16763e-05 | -4.50641e-05 | -0.000213069 | 0.000132699 | 0.62365 | 1 | 7934 |
| paired | token | da-en | 0.00202027 | 0.00156685 | -0.00045342 | -0.00141627 | 0.00072667 | 0.43485 | 1 | 4177 |
| paired | segment | en-da | 0.00687637 | 0.00102246 | -0.00585391 | -0.00967735 | -0.00254548 | 0.0011 | 0.0079814 | 4203 |
| paired | segment | en-de | -0.000305539 | -0.000347416 | -4.1877e-05 | -0.00139182 | 0.00158824 | 0.9548 | 1 | 3243 |
| paired | segment | en-es | 0.000913694 | 0.000861036 | -5.26586e-05 | -0.00124158 | 0.00130882 | 0.9317 | 1 | 3330 |
| paired | segment | en-hi | 0.0113709 | 0.00464935 | -0.00672154 | -0.0107026 | -0.00292015 | 0.001 | 0.0079814 | 2851 |
| paired | segment | en-zh | -9.36567e-05 | -0.000172929 | -7.92727e-05 | -0.000403778 | 0.000230255 | 0.64595 | 1 | 5922 |
| paired | segment | da-en | 0.00214985 | 0.0018058 | -0.000344048 | -0.00203745 | 0.00188592 | 0.73615 | 1 | 3493 |
| full | token | en-da | 0.00212823 | 0.00117445 | -0.000953775 | -0.00167069 | -0.000256588 | 0.00745 | 0.0368952 | 12582 |
| full | token | en-de | -0.000428043 | -0.000608014 | -0.000179971 | -0.00078885 | 0.000484821 | 0.5689 | 1 | 3964 |
| full | token | en-es | 0.000318087 | 0.000320122 | 2.03435e-06 | -0.000401768 | 0.000393723 | 0.99165 | 1 | 4085 |
| full | token | en-hi | 0.0060427 | 0.00379462 | -0.00224808 | -0.00406697 | -0.000504077 | 0.0165 | 0.06591 | 4974 |
| full | token | en-zh | 0.000466162 | 0.000403003 | -6.31595e-05 | -0.000401074 | 0.00023542 | 0.69885 | 1 | 13309 |
| full | token | da-en | 0.00202027 | 0.00156685 | -0.00045342 | -0.00141627 | 0.00072667 | 0.43485 | 0.892587 | 4177 |
| full | segment | en-da | 0.00446284 | 0.00124844 | -0.0032144 | -0.00503748 | -0.0017145 | 0.00015 | 0.00150968 | 10314 |
| full | segment | en-de | -0.000328384 | -0.000344194 | -1.58101e-05 | -0.00136661 | 0.00162078 | 0.98105 | 1 | 3250 |
| full | segment | en-es | 0.00123613 | 0.00130486 | 6.87283e-05 | -0.00127307 | 0.00158907 | 0.92495 | 1 | 3375 |
| full | segment | en-hi | 0.0112358 | 0.00459977 | -0.00663599 | -0.010415 | -0.00297115 | 0.00075 | 0.006 | 2932 |
| full | segment | en-zh | 0.00150568 | 0.000998481 | -0.000507198 | -0.00138572 | 0.000257958 | 0.20085 | 0.474736 | 10374 |
| full | segment | da-en | 0.00214985 | 0.0018058 | -0.000344048 | -0.00203745 | 0.00188592 | 0.73615 | 1 | 3493 |

**Consequence.** The main analysis keeps the authors' definition, the mean per subword; the sum is a sensitivity analysis. The drop from V10 to V11 comes from the new zh/ja surprisal values. This check cannot tell whether their numerator or their divisor matters more. The next section changes one of the two at a time.

## Divisor check: numerator or divisor?

This check keeps the mean per subword and changes one part of it at a time, for zh/ja rows only. `num_only` divides the V11 sum by the V10 piece count. `div_only` divides the V10 sum by the V11 piece count. Together with V10 and `v10len` (V11 sum, V11 piece count) they form a 2 × 2 design. The length control and all other columns are those of V10 in all four conditions. The folds are those of the main runs (160 new tasks; all fits converged).

**Short answer: the new piece counts lower the pooled effect. Whether they matter more than the new sums is not settled.** The divisor effect is significantly negative in both samples and the numerator effect is not. The direct comparison of the two misses the fixed criterion in both samples.

### Primary tests (fixed before the run; segment level, Holm over four tests)

`numerator` is the effect of the V11 sums, averaged over both divisors. `divisor` is the effect of the V11 piece counts, averaged over both sums. The two add up to `total` = `v10len` − V10. This keeps the V10 length control, so it differs slightly from the V10 → V11 drop reported above. Negative values mean a smaller held-out gain of `nllb_lim` for TrtT.

| sample | contrast | difference | ci_low | ci_high | p | p_holm |
|---|---|---|---|---|---|---|
| paired | numerator | -4.42996e-05 | -0.000396093 | 0.000276489 | 0.8107 | 0.886 |
| paired | divisor | -0.000773838 | -0.00129126 | -0.000262751 | 0.0021 | 0.0063 |
| full | numerator | -0.000166778 | -0.000618227 | 0.000247319 | 0.443 | 0.886 |
| full | divisor | -0.000850835 | -0.00127098 | -0.000433391 | 0.0002 | 0.0008 |

### Contrasts needed to read them (segment level, unadjusted p)

| sample | contrast | difference | ci_low | ci_high | p |
|---|---|---|---|---|---|
| paired | numerator_minus_divisor | 0.000729538 | -3.39936e-05 | 0.00148122 | 0.05525 |
| paired | interaction | 0.000173636 | -8.14588e-05 | 0.000441944 | 0.20755 |
| paired | numerator_at_V10_pieces | -0.000131118 | -0.000582379 | 0.00030426 | 0.58425 |
| paired | divisor_at_V10_sum | -0.000860656 | -0.0014075 | -0.000340963 | 0.00135 |
| paired | total | -0.000818138 | -0.00126453 | -0.000414737 | 0.0002 |
| full | numerator_minus_divisor | 0.000684056 | -5.8732e-05 | 0.00138708 | 0.0636 |
| full | interaction | 0.000431739 | 0.000193054 | 0.000696163 | 0.00055 |
| full | numerator_at_V10_pieces | -0.000382648 | -0.000909426 | 0.000105351 | 0.13415 |
| full | divisor_at_V10_sum | -0.0010667 | -0.00154679 | -0.000604808 | 0.0001 |
| full | total | -0.00101761 | -0.00149999 | -0.000557998 | 0.00015 |

**Reading against the fixed rule.** "The drop comes mainly from the divisor" required three things: a significant negative divisor effect, a non-significant numerator effect, and `numerator_minus_divisor` > 0 with p < .05. The first two hold in both samples. The third does not (p = 0.055 paired, 0.064 full). By the rule, we draw no conclusion about which part dominates. Paired is a subset of full, so the agreement of the two samples is not an independent replication.

1. **The new piece counts lower the gain.** The divisor effect is -0.000774, 95% CI [-0.001291, -0.000263] in paired (Holm p = 0.0063) and -0.000851, 95% CI [-0.001271, -0.000433] in full (Holm p = 0.0008).
2. **An effect of the sums is not shown, but also not excluded.** The numerator effect is -0.000044, 95% CI [-0.000396, 0.000276] in paired and -0.000167, 95% CI [-0.000618, 0.000247] in full.
3. **In full, the two parts interact** (p = 0.00055), so we give no shares. With the other part kept at V10, the new piece counts change the gain by -0.001067 (p = 0.0001) and the new sums by -0.000383 (p = 0.13). Paired shows no clear interaction (p = 0.21).

### `nllb_lim` for TrtT, pooled, vs controls: the four conditions

One-sided source-sentence p, without multiplicity correction.

| condition | paired token | paired segment | full token | full segment |
|---|---|---|---|---|
| V10 | 0.000235 (p = 0.105) | 0.000896 (p = 0.00435) | 0.000575 (p = 0.0157) | 0.001770 (p = 5e-05) |
| num_only | 0.000169 (p = 0.183) | 0.000765 (p = 0.0432) | 0.000384 (p = 0.0432) | 0.001387 (p = 0.0033) |
| div_only | -0.000093 (p = 1) | 0.000035 (p = 0.34) | 0.000030 (p = 0.408) | 0.000703 (p = 0.0184) |
| v10len | -0.000087 (p = 0.977) | 0.000078 (p = 0.355) | 0.000083 (p = 0.291) | 0.000753 (p = 0.0307) |

### What else the check shows (exploratory)

- **The divisor acts through the shared slope.** For segments, the surprisal slope falls from 0.0251 to 0.0050 in paired and from 0.0343 to 0.0158 in full when only the piece counts change. It stays at 0.0258 and 0.0334 when only the sums change. The divisor effect falls mainly on languages whose features did not change. In paired they contribute -0.000895, while the zh/ja rows themselves gain slightly (+0.000121 together). In full they contribute -0.000592 of -0.000851.
- **The divisor effect includes a shift in level.** Fewer pieces raise the zh/ja means relative to the other languages. For zh segments the mean `xent` is 3.21 in V10, 2.06 in `num_only`, 4.52 in `div_only` and 2.91 in V11. The check cannot separate this shift from changes within a language.
- **Word level:** the divisor effect passes BH only in full (-0.000423, q = 0.0017; paired -0.000292, q = 0.17). The numerator effect passes in neither sample.
- **Production duration:** the new piece counts also lower the gain of MT surprisal, in all four settings (q ≤ 0.00093); no numerator effect passes BH. MT surprisal still predicts duration in all four conditions (all p < .001).
- **Monolingual surprisal:** neither part passes BH for target reading.

q values are BH-adjusted over the 56 contrasts of each sample.

### Numerator and divisor effects by target language (`nllb_lim`, TrtT, segments)

| sample | contrast | ja | zh | other languages | total |
|---|---|---|---|---|---|
| paired | numerator | -5.82631e-05 | -9.60191e-05 | 0.000109983 | -4.42996e-05 |
| paired | divisor | 7.10632e-05 | 4.96804e-05 | -0.000894582 | -0.000773838 |
| full | numerator | 6.31747e-05 | -0.000260256 | 3.0303e-05 | -0.000166778 |
| full | divisor | -0.000121682 | -0.000137288 | -0.000591864 | -0.000850835 |

### Input means for zh and ja

| level | tgt_lang | rows | nllb_pieces_v10 | nllb_pieces_v11 | xent_v10 | xent_num_only | xent_div_only | xent_v11 |
|---|---|---|---|---|---|---|---|---|
| token | ja | 11950 | 1.51715 | 1.16544 | 3.0221 | 3.81124 | 4.12258 | 4.5377 |
| token | zh | 22103 | 1.86893 | 1.36493 | 3.41869 | 2.2598 | 4.74432 | 3.09691 |
| segment | ja | 9127 | 3.86524 | 3.00866 | 3.02754 | 3.27507 | 4.18911 | 4.1982 |
| segment | zh | 23476 | 2.94122 | 2.15607 | 3.20518 | 2.06485 | 4.52302 | 2.90777 |

**Consequence.** `num_only` and `div_only` are diagnostic mixtures, not new surprisal measures. The main analysis is unchanged. The check supports a limited statement: at least part of the drop in the pooled effect comes from dividing by fewer pieces, so this effect is sensitive to how zh/ja words are split into subwords.

## Sensitivity analysis: the artificial word-start marker in zh source sentences

E11 repairs the target side only. The Chinese source sentences of zh-pt (MS13) are still encoded word by word as in the authors' code, so every word gets an artificial `▁` in the NLLB input and an artificial space in the mGPT input. This test applies the same repair to the zh source sentences. Only these sessions were re-extracted; all other features are unchanged. The 106 pooled comparisons of each sample were refitted. zh-pt is not analysed as a language pair, so the 636 per-pair results are unchanged and only their BH q values move. The baseline is the acceptance run of the pipeline; its 742 results per sample equal those of this report (checked).

The repair affects 21 sessions: 1,366 token-segment, 1,534 segment-token and 97 sentence-sentence rows (1.3%, 1.5% and 1.8%).

### Features of the zh source rows (before → after; r between the two)

| feature | token-segment | r | segment-token | r |
|---|---|---|---|---|
| source subwords per unit | 1.839 → 1.367 | — | 2.151 → 1.598 | — |
| `mgpt_lim` | 3.613 → 3.999 | 0.869 | 3.536 → 4.012 | 0.868 |
| `nllb_lim` | 2.967 → 2.915 | 0.974 | 2.933 → 2.883 | 0.976 |
| `x2cont` | 0.476 → 0.462 | 0.945 | 0.460 → 0.442 | 0.943 |
| `x2eos` | 17.492 → 14.782 | 0.974 | 17.421 → 14.818 | 0.977 |
| `eos_xatt` | 36.516 → 28.118 | 0.998 | 36.002 → 27.739 | 0.998 |
| `tgtseq2x` | 0.319 → 0.310 | 0.773 | 0.327 → 0.320 | 0.788 |
| `cont2x` | 0.508 → 0.490 | 0.667 | 0.489 → 0.474 | 0.701 |

The repair removes about 26% of the source subwords. `mgpt_lim` and `nllb_lim` are means per subword, so part of the rise in `mgpt_lim` comes from the smaller divisor.

### Effect on the results

| sample | pooled comparisons refitted | significant (before → after) | lost | gained | change / CI half-width: median | largest |
|---|---|---|---|---|---|---|
| paired | 106 | 124 → 121 | 3 | 0 | 0.016 | 0.155 |
| full | 106 | 148 → 150 | 0 | 2 | 0.015 | 0.114 |

| sample | scope | case | model | reference | Δllh | q | why |
|---|---|---|---|---|---|---|---|
| paired | all | src_token_TrtS | mgpt_lim | control | 0.003393 → 0.003070 | 0.04856 → 0.05931 | refitted |
| paired | all | src_token_TrtS | mgpt_lim+tgtseq2x | control | 0.003977 → 0.003645 | 0.03876 → 0.05313 | refitted |
| paired | da-en | tgt_segment_Dur | nllb_lim | control | 0.011373 → 0.011373 | 0.04937 → 0.05018 | BH ranking only |
| full | all | src_token_TrtS | mgpt_lim+x2eos | control | 0.004914 → 0.004994 | 0.0584 → 0.04281 | refitted |
| full | da-en | tgt_segment_Dur | nllb_lim+eos_xatt | control | 0.010455 → 0.010455 | 0.05005 → 0.04971 | BH ranking only |

**In short: the effect is small, and the primary analysis stays as it is.** No pooled gain moved by more than 0.155 (paired) or 0.114 (full) half-widths of its original 95% interval; the medians are 0.016 and 0.015. The 5 comparisons that change classification have q between 0.0388 and 0.0593 before and after; for 2 of them only the BH ranking moved. The largest changes concern `eos_xatt` for target reading, which stays far from significance (q ≥ 0.24).

**One conclusion is affected: monolingual surprisal for source-word reading.** It still passes in full (Δllh 0.003124 → 0.002908, q 0.0265 → 0.031). In paired it no longer passes (Δllh 0.003393 → 0.003070, q 0.0486 → 0.0593). In paired this result lies at the threshold and is not robust to the repair. No other pooled single predictor changes classification. The 2 per-pair comparisons in the table keep their gain and p value; they cross the threshold only because their BH q moved, as the pooled and per-pair comparisons of a sample form one BH family.

**Why the effect is small.** The affected rows are 1.3–1.8% of each grain and enter only the pooled analyses. For these rows themselves the change is not small (mean `eos_xatt` 36.5 → 28.1). Any analysis of the zh source sentences or of zh-pt on its own needs the repair first.

**How it is handled.** The primary results and the three diagnostics of this report use features without this repair. The repair is not merged into the main pipeline; PATCHES records it as a known remaining deviation. The difference between before and after was not tested; the multiple of the interval half-width is a descriptive scale only.

## Comparison with the Author Script

The primary counts are 226 of 530 for AUTHOR (row-level test), 124 of 742 for DEBUG/paired and 148 of 742 for DEBUG/full (source-group test). With the same source-group test, AUTHOR has 105. 21 AUTHOR comparisons are ineligible because a contributing fit did not converge.

| pipeline | sample | planned | eligible | primary_positive_BH | source_positive_BH | notebook_decision |
|---|---|---|---|---|---|---|
| AUTHOR | paired | 530 | 509 | 226 | 105 | 269 |
| DEBUG | paired | 742 | 742 | 124 | 124 | 124 |
| DEBUG | full | 742 | 742 | 148 | 148 | 148 |

Among the 509 comparisons eligible in both pipelines, source-group classifications go from 105 positive in AUTHOR to 87 in DEBUG/paired (63 retained, 42 lost, 24 gained) and 109 in DEBUG/full (66 retained, 39 lost, 43 gained). The DEBUG totals also include 11 and 12 positive comparisons that only became eligible after the convergence repair, and 26 and 27 from the two added language pairs. DEBUG is corrected over 742 tests and AUTHOR over 530, so the DEBUG threshold also depends on the added pairs.

| sample | common_eligible | author_source_BH | debug_source_BH | retained | lost | gained | newly_eligible | positive_among_newly_eligible |
|---|---|---|---|---|---|---|---|---|
| paired | 509 | 105 | 87 | 63 | 42 | 24 | 21 | 11 |
| full | 509 | 105 | 109 | 66 | 39 | 43 | 21 | 12 |

On 39,537 common source-word rows, the monolingual-surprisal gain falls from 0.013901 in AUTHOR to 0.003441 in DEBUG/paired (95% interval of the change [-0.020070, 0.000484]). For source segments it falls from 0.010194 to 0.002434; for target words it rises from -0.002173 to 0.001699. The MT-surprisal gain for target segments falls from 0.003348 to 0.000115 (interval of the change [-0.003933, -0.002562]). These compare complete pipelines and do not isolate a single repair.

## 8.1 Surprisal and the Fidelity–Fluency Interpretation

On the target units scored for production duration, the repaired LM and MT surprisal are positively associated: Pearson r = 0.2144 (word) and 0.1845 (segment) in paired, 0.1945 and 0.1596 in full. E11 changes this very little (control: 0.2217, 0.1919, 0.2053, 0.1701). AUTHOR has near-zero coefficients. This subset therefore does not show the negative association that the paper uses to argue for a fidelity–fluency trade-off. It is not assumed to be the paper's correlation sample, and no independent-row p values are given.

| pipeline | sample | level | n_units | pearson_r | spearman_rho |
|---|---|---|---|---|---|
| AUTHOR | paired | token | 66614 | -0.00350037 | 0.00738805 |
| AUTHOR | paired | segment | 52864 | -0.0121739 | 0.00303868 |
| DEBUG | paired | token | 66628 | 0.214426 | 0.324765 |
| DEBUG | paired | segment | 52882 | 0.18451 | 0.297129 |
| DEBUG | full | token | 77167 | 0.19449 | 0.312332 |
| DEBUG | full | segment | 61904 | 0.159554 | 0.280903 |

## 8.2 Translatability by Parts of Speech

Figure 6 uses source POS labels from the frozen CRITT ST tables, checked against their hashes, and the seven major multilingual studies, as in the notebook. Joins require an exact, unambiguous match; unresolved rows are exported. The DEBUG panels show V11 features. Paired rows were selected by their identities in the control, because E11 changes one identity column of zh/ja rows.

| pipeline | sample | outcome | rows | mapped | missing | coverage_pct |
|---|---|---|---|---|---|---|
| AUTHOR | paired | TrtS | 28230 | 27952 | 278 | 99.0152 |
| AUTHOR | paired | Dur | 33115 | 32744 | 371 | 98.8797 |
| DEBUG | paired | TrtS | 28230 | 27952 | 278 | 99.0152 |
| DEBUG | paired | Dur | 33115 | 32744 | 371 | 98.8797 |
| DEBUG | full | TrtS | 28759 | 28471 | 288 | 98.9986 |
| DEBUG | full | Dur | 33519 | 33137 | 382 | 98.8603 |

For target duration, the allocation key includes the target sentence, and the denominator is computed before rows without POS are removed (N10). The table counts source-word rows whose old and corrected denominators differ.

| pipeline | sample | n_rows | changed_denominator | old_max | fixed_max |
|---|---|---|---|---|---|
| AUTHOR | paired | 33115 | 11361 | 18 | 18 |
| DEBUG | paired | 33115 | 11759 | 18 | 18 |
| DEBUG | full | 33519 | 11818 | 18 | 18 |

Open-class words had longer mean reading and allocated production times than function categories in both samples. The comparison is descriptive and not adjusted for length, frequency or translator.

| sample | outcome | open_mean_log | function_mean_log | n_open | n_function |
|---|---|---|---|---|---|
| full | Dur | 7.54052 | 6.95069 | 18260 | 11774 |
| full | TrtS | 7.43645 | 6.81559 | 16307 | 9675 |
| paired | Dur | 7.5345 | 6.94054 | 18028 | 11633 |
| paired | TrtS | 7.42581 | 6.80715 | 15999 | 9491 |

## Multiplicity, Scope and Conclusion

The BH family of each pipeline/sample is the declared primary analysis (AUTHOR 530, DEBUG 742). Within it, Holm retains 37 (paired) and 53 (full) DEBUG comparisons. With 19,999 draws, the smallest possible DEBUG p is 0.00005. This is above the first Holm threshold over all 2,014 tests, so joint Holm cannot reject at this resolution. The AUTHOR test (1,000 draws, 530 tests) has the same limit.

The V11 runs support MT surprisal as a predictor of production duration. They also support a selective additional role of encoder context attention (source reading), decoder context attention (target words, production duration) and decoder entropy (segment duration). Monolingual surprisal passes only for source-word reading, and in paired this result is not robust to the zh-source repair. For target reading, the pooled MT-surprisal effect found in the control does not survive the zh/ja encoding repair (E11). The effect persists within en-hi and en-da, and it depends on averaging surprisal per subword. EOS-directed attention and a negative fidelity–fluency relation remain unsupported.

Source-group inference is conditional on the fitted predictions and does not include parameter uncertainty or crossed translator dependence.

## Provenance

V11 features and Translog were checked against the hashes recorded by the Mogon runs before any table was built. All per-row results come from the returned task files of the main runs (742 comparisons per sample). The ja/zh diagnostic (jobs 937911, 937912), the sum check (jobs 939520, 939521) and the divisor check (jobs 942588, 942589) were summarised on Mogon. The common-row comparison with AUTHOR was recomputed locally and agrees with the Mogon version. The EOS sensitivity path (DEBUG-EOS) was run on the control features only, where it changed no classification. The cross-check against lim_final is not part of this report. The zh-source sensitivity analysis (jobs 971597–971601) was run on Mogon; its returned comparison tables were checked here against the results of this report.

References:

Lim, Z. W., Vylomova, E., Kemp, C., & Cohn, T. (2024). Predicting Human Translation Difficulty with Neural Machine Translation. Transactions of the Association for Computational Linguistics, 12, 1479–1496. https://aclanthology.org/2024.tacl-1.81/

Oh, B.-D., & Schuler, W. (2024). Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (pp. 3464–3472). https://aclanthology.org/2024.emnlp-main.202/

Pimentel, T., & Meister, C. (2024). How to Compute the Probability of a Word. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (pp. 18358–18375). https://aclanthology.org/2024.emnlp-main.1020/
