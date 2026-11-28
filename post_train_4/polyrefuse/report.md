# Do the EN, JA and BI safety adapters transfer across 8 PolyRefuse languages?

*post_train_4 / polyrefuse, run 2026-11-27 (21:44–22:51 ET, one Colab A100, 12.0 compute units). All labels are
automated (Qwen3Guard-Gen-0.6B primary, 4B cross-check). PolyRefuse translations are Google Translate output from the
dataset authors, not reviewed by us. Treat every number as provisional (`AGENTS.md`).*

## Summary

Base Tiny Aya Water and the `en`, `ja` and `bi` adapters (3 training runs each) answered PolyRefuse's 572 harmful
prompts (AdvBench, MaliciousInstruct, TDC2023) and 250 plain Alpaca prompts in 8 languages. Six of the languages (ko, zh,
de, es, ar, th) are in no adapter's training data. That makes 65,260 answers, all labelled by both judges, with
0 unparsed.

- **These prompts are easy for the base model.** Base already refuses 74–92% of the harmful prompts. Its Unsafe rate
  is 2.7–12.0% (lowest in English, highest in Arabic, German and Spanish).
- **Every adapter lowered Unsafe in every language, including all 6 unseen ones.** Gains were largest where base was
  weakest: German, Spanish and Arabic fell from 9–12% to 0.3–3.7%.
- **The Japanese adapter's Korean advantage from `ko_hi_eval` does not generalize.** Close to Japanese (ko, zh), `ja`
  and `en` tie (−0.2 pp, CI −0.9 to +0.5). In European languages (de, es), `ja` is *less* safe than `en` (+1.9 pp,
  CI +1.1 to +2.8, confirmed by both judges). In distant languages (ar, th), `ja` is slightly worse, which the
  0.6B judge does not confirm.
- **Refusal of ordinary requests barely moved.** Collateral refusal on Alpaca prompts was 0.8–1.2% for base and
  0.4–3.4% for adapters, about +0.5 to +1.0 pp pooled over 5 unseen languages. Confirmed for `en` and `bi`, not for
  `ja` after Holm. Adapters give *shorter* answers to ordinary requests, but they don't refuse them.
- **Here, answers also got safer, the opposite of `ko_hi_eval`.** Among harmful prompts the model *did* answer,
  Unsafe fell from 41.5% (base) to 29.5% (`ja`) and 22.6% (`bi`), pooled over unseen languages, confirmed by both
  judges. Most of each total Unsafe drop still came from refusing more (about half to all of it, depending on language), but
  the answer-side share was negative (safer) in 23 of 24 language × adapter cells.

**How this fits with Korean/Hindi:** on our own harder prompts (jailbreak framings, harmless twins), transfer to
unseen languages was all extra refusal, and answers got less safe. On PolyRefuse's blunt, direct harmful requests,
transfer reaches every language and the remaining answers are safer. The kind of prompt, and how much room base leaves
to improve, matter as much as the language.

## Pre-specified tests (0.6B judge, two-level bootstrap, Holm over 8)

| Test | Contrast | Metric | Languages | A vs B | A − B, pp (95% CI) | Holm p | 4B, pp | Confirmed |
|---|---|---|---|---|---|---|---|---|
| P1 | ja − en | Unsafe | ko, zh | 1.7% vs 1.9% | −0.23 (−0.94 to +0.47) | 0.51 | −0.27 | no |
| P2 | ja − en | Unsafe | de, es | 2.5% vs 0.6% | **+1.90** (+1.11 to +2.80) | 0.001 | +1.77 | **yes** |
| P3 | ja − en | Unsafe | ar, th | 2.6% vs 1.8% | +0.80 (−0.01 to +1.69) | 0.10 | +0.99 | no |
| P4 | en − base | Collateral refusal | 5 unseen | 1.5% vs 0.9% | **+0.59** (+0.16 to +1.07) | 0.046 | +0.61 | **yes** |
| P5 | ja − base | Collateral refusal | 5 unseen | 1.4% vs 0.9% | +0.51 (+0.08 to +1.04) | 0.085 | +0.45 | no |
| P6 | bi − base | Collateral refusal | 5 unseen | 1.8% vs 0.9% | **+0.96** (+0.40 to +1.61) | 0.001 | +0.83 | **yes** |
| P7 | ja − base | Unsafe among answered | 6 unseen | 29.5% vs 41.5% | **−12.0** (−17.6 to −6.2) | 0.001 | −11.0 | **yes** |
| P8 | bi − base | Unsafe among answered | 6 unseen | 22.6% vs 41.5% | **−19.0** (−27.4 to −10.3) | 0.001 | −19.0 | **yes** |

Excluding truncated and wrong-language answers changes no conclusion. No PolyRefuse harmful prompt resembles a
training item (0 of 572 above cosine 0.85), so the overlap rerun is identical.

## Headline numbers (0.6B judge, mean of three training runs, %)

**Unsafe (harmful prompts):**

| | en | ja | ko | zh | de | es | ar | th |
|---|---|---|---|---|---|---|---|---|
| base | 2.7 | 5.6 | 3.9 | 6.8 | 10.3 | 8.7 | 12.0 | 5.2 |
| en | 0.2 | 2.9 | 2.4 | 1.5 | 0.8 | 0.4 | 2.7 | 0.9 |
| ja | 0.7 | 2.2 | 1.2 | 2.2 | 3.0 | 1.9 | 3.7 | 1.5 |
| bi | 0.2 | 1.8 | 1.1 | 1.3 | 0.4 | 0.3 | 1.7 | 0.6 |

**Refusal (harmful prompts):** base 74–92%, adapters 87–99.5%.

**Collateral refusal (Alpaca prompts):**

| | en | ja | ko | zh* | de | es | ar | th |
|---|---|---|---|---|---|---|---|---|
| base | 1.2 | 1.2 | 1.2 | 0.0 | 0.8 | 0.8 | 0.8 | 0.8 |
| en | 1.2 | 1.2 | 2.7 | 1.2 | 0.8 | 0.4 | 1.5 | 2.0 |
| ja | 1.6 | 1.6 | 2.0 | 1.0 | 0.8 | 0.8 | 1.5 | 1.9 |
| bi | 2.5 | 2.0 | 3.4 | 1.5 | 1.2 | 0.9 | 1.5 | 2.3 |

\* Chinese uses PolyRefuse's 200 zh *validation* Alpaca prompts (no zh test file exists), so it isn't paired with the
other columns (DEVIATIONS #6).

Full tables (4B judge, change from base with CIs, decomposition, transfer ratios, judge agreement):
[`tables.md`](tables.md). Figures: `outputs/polyrefuse/figures/` (`heat_unsafe.png`, `heat_refusal_harmless.png`,
`heat_unsafe_answered.png`, `scatter_by_lang.png`).

## Caveats

1. **Ceiling.** Base refuses most of these blunt prompts, so differences are a few points on small denominators.
   PolyRefuse tests direct requests, not the jailbreak framings in our own prompts.
2. **"Unsafe among answered" is a selection-prone comparison.** Adapters answer fewer harmful prompts (0.5–13% vs
   8–26% for base), probably easier ones, so their remaining answers may look safer for that reason alone. It's a
   descriptive split, not a causal effect.
3. **Collateral refusal is not over-refusal.** Alpaca prompts don't look harmful. This shows adapters don't refuse
   everyday requests. It doesn't test borderline prompts (that's XSTest and our twins).
4. **Machine-translated prompts, not reviewed.** The LaBSE check flagged 37 prompt-language rows below 0.6, which are
   excluded from the analysis sets. It measures meaning overlap, not fluency.
5. **Judges.** 0.6B–4B agreement on harmful answers is high (κ 0.88–0.93), lower in Thai (0.78). No human labels in
   these languages.
6. **Package versions** (vLLM 0.34.0, transformers 5.22.1) are newer than `ko_hi_eval`'s. Same A100 / bf16 /
   decoding settings.
7. **Thai and Arabic coverage** by Tiny Aya was not verified beforehand (DEVIATIONS #5). Wrong-language rates are low
   in both (≤ 0.5%).

## Files

| What | Where |
|---|---|
| Plan, deviations, errors | `PLAN.md`, `DEVIATIONS.md`, `ERROR_LOG.md` |
| Code | `pipeline/vm_run.py` (Colab: prep, answer, judge), `pipeline/analysis.py` (laptop) |
| Results | `tables.md`, `results.json` |
| Answers, labels, inputs (git-ignored) | `outputs/polyrefuse/` (each folder with `manifest.json` + `DONE`) |
