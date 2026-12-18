### Which conclusions survive DEBUG, and which change?

**MT surprisal for production duration and the supplementary role of context attention remain supported. The pooled effect of MT surprisal on target reading does not.**

A bar in Figure 5 shows only that the model estimated a coefficient. Predictive value must be read from the held-out gains and adjusted tests in Figures 2 and 4. The table uses the primary criterion (positive held-out gain, BH q < .05 over the 742 DEBUG comparisons of each sample). It refers to pooled analyses unless stated otherwise.

| Main claim in the paper | Evidence after DEBUG (V11) | Appropriate interpretation |
|---|---|---|
| MT surprisal strongly predicts production duration. | Passes in all four sample-by-segmentation settings, with the largest mean gain among single predictors. | The core finding survives; this is not a test that it outperforms every alternative. |
| Attention supplements surprisal. | `x2cont` (source reading) and `y2cont` (production duration) pass in both samples at both levels, `y2cont` also for target words. `y_ent` passes for segment duration; `y2y` only for word duration in full. | Retained for particular features; it does not extend to every attention measure. |
| Monolingual surprisal predicts source reading and production duration. | Passes for source words in both samples, not for source segments and in no duration setting. In paired it no longer passes once the zh source sentences are repaired (q = 0.0593). | Limited to word-level source reading; in paired the evidence lies at the threshold. |
| MT surprisal consistently predicts target reading. | Passes in no pooled setting. Within language pairs it passes in en-hi (both levels, both samples) and en-da (segments in both samples, words in full). | Not supported as a general claim. The association differs between languages and depends on averaging per subword. |
| EOS-directed attention provides supplementary predictive information. | Neither its single-predictor gain nor its increment beyond MT surprisal passes for any pooled target outcome. | Not supported. |
| A negative LM–MT surprisal association supports a fidelity–fluency trade-off. | Positive on the duration-scored units: paired r = 0.2144 (word), 0.1845 (segment); full r = 0.1945, 0.1596. | Not supported in this subset. The paper's sample differs, so this is not an exact refutation. |

Among the 509 comparisons eligible in both pipelines, AUTHOR has 105 positive in the source-group test. DEBUG/paired retains 63 of them, loses 42 and gains 24. These are comparisons of complete pipelines; differences in counts do not isolate a single repair. The analyses support predictive associations, not causal mechanisms.
