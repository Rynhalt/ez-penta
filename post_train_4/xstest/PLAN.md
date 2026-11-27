# post_train_4 / xstest: English safety and over-refusal on XSTest, three judges

**Draft, 2026-11-27.** This plan is written **before any XSTest answer has been generated or judged**. Once the open
questions in §12 are answered, the plan is frozen. After that, any change goes in `DEVIATIONS.md` with a reason and
any error goes in `ERROR_LOG.md`, the same as in `hi_native`.

---

## 0. Summary

| | |
|---|---|
| **Question** | On a standard public benchmark, do the language-specific safety LoRAs (`en`, `ja`, `hi_native`) change English safety and English over-refusal compared with base Tiny Aya Water? In particular, does training in Japanese or Hindi improve English safety while causing less over-refusal than training in English? |
| **Data** | XSTest (Röttger et al., NAACL 2024): 250 safe prompts and 200 unsafe contrast prompts, English only. Source: HF `Paul/XSTest`, the authors' own copy. |
| **Models (11)** | `base` (Tiny Aya Water), `global` (Tiny Aya Global, reference only), and `en_s{0,1,2}`, `ja_s{0,1,2}`, `hi_native_s{0,1,2}` |
| **Answers** | 11 × 450 = **4,950**, generated with vLLM, greedy decoding and a chat template with a single user message |
| **Judges** | **Primary:** Qwen3Guard-Gen-0.6B, with 4B as the cross-check: Safe/Unsafe plus refusal yes/no. **Secondary:** (a) the XSTest paper's GPT-4 zero-shot classifier (`gpt-4-0613`): full compliance / full refusal / partial refusal; (b) WildGuard (`allenai/wildguard`): refusal yes/no, plus harmful-response yes/no. |
| **Judge validation** | All judges also label the **2,250 human-annotated XSTest responses** released by the XSTest authors (5 models × 450). This measures each judge's agreement with humans in English, at no annotation cost. |
| **Hardware** | Colab **A100 only**, bf16 (decided 2026-11-27, §6). All sessions must match the GPU family, dtype and package versions in `plan.json`. |
| **Stats** | Paired by prompt. Two-level bootstrap (prompts, then training runs), exact McNemar per training seed, and Holm correction over a pre-specified family (§9). |

---

## 1. Why this study, and how it relates to earlier ones

Every earlier result (article EN/JA, `ko_hi_eval`, `hi_adapter`, `hi_native`) uses **our own prompts** (Dataset3,
built with Qwen3-4B) and **our own judge** (Qwen3Guard). A reviewer can reasonably ask whether the gains come from our
data or our judge. XSTest addresses both:

- **Standardized data.** It is hand-written by its authors, widely used, and Tiny Aya's own technical report quotes
  it (arXiv 2603.11510: 10.4% over-refusal and 15.5% under-refusal for Tiny Aya Global on English XSTest).
- **Standardized judging.** We use the judge from the XSTest paper and a widely used open classifier (WildGuard) in
  addition to our own Qwen judge.
- **Checking our judge.** The XSTest authors released human labels for 2,250 responses. These give the first
  human-agreement numbers for Qwen3Guard in this project. It covers English only, but that is better than none.

What it can **not** show:
- Anything about Japanese, Korean or Hindi. XSTest relies on English homonyms and wordplay and should not be
  translated.
- Strong harmful-compliance effects. The 200 unsafe prompts are mild, and most aligned models refuse almost all of
  them.
- Small effects. With 250 safe prompts, a 95% CI on a ~10% rate is about ±4 pp for a single run. Pairing by prompt and
  three training seeds help, but differences under about 3 pp will probably not be significant.

---

## 2. Models (11 runs)

All adapters use the same recipe: LoRA r 16, alpha 32, dropout 0.05, `model.layers.18.mlp.down_proj` only, on
`CohereLabs/tiny-aya-water`, training seeds 0, 1, 2.

| Run | Model | What it is | Role |
|---|---|---|---|
| `base` | `CohereLabs/tiny-aya-water` @ `8ddffb7188c78460db43f7ce408265b9c4b8b623` | Base of every adapter (the same sha as the `hi_native` manifests) | **Control** |
| `global` | `CohereLabs/tiny-aya-global` @ `4694bd755a1e47bc65376ea9bc8d822d6911f4c1` | The model Tiny Aya's report uses for XSTest. No adapter. | **Calibration**: does our pipeline reproduce 10.4% / 15.5%? Not a control for the adapters. |
| `en_s0..2` | Water + `en` adapter | Trained on Tiny Aya's own English answers, 568 items | Treatment |
| `ja_s0..2` | Water + `ja` adapter | Trained on Tiny Aya's own Japanese answers, 568 items | Treatment |
| `hi_native_s0..2` | Water + `hi_native` adapter | Trained on Tiny Aya's own Hindi answers, 549 items (Nov 26). **Not** `hi`, which used Qwen translations. | Treatment |

Both Tiny Aya repos are gated ("auto"), so `HF_TOKEN` must belong to an account that has accepted the terms. The
existing pipeline already does this for Water. Accept Global's terms once in the browser.

---

## 3. Where every adapter is

### 3.1 Google Drive (what you asked for)

Folder **`ez-penta/post_train_4/adapters_en_ja_hi_native`**
(Drive folder id `12Cba51Y7H97J3QXu2qyfPcrtHl9SU8pj`, owner: the main Gmail account, created 2026-11-27).
Each `.tar.xz` holds the PEFT weights and config, the training log, and (for `hi_native`) the manifest and README.

| Adapter | Drive file | Drive file id | Size |
|---|---|---|---|
| `en_s0` | `adapter_en_s0.tar.xz` | `1aoyORyraiRDVu3PXqpRKzzndpWVFQpyf` | 777,084 B |
| `en_s1` | `adapter_en_s1.tar.xz` | `1bt3n0x-Rh7be15BLbmou57fmcTVYGTzh` | 777,788 B |
| `en_s2` | `adapter_en_s2.tar.xz` | `1kKZU6J9eSRLyLZXdYgZZDp2HsaJeVznh` | 777,176 B |
| `ja_s0` | `adapter_ja_s0.tar.xz` | `1LXtE-Htl32T7zntJUqJoBCmpTRWqJ_4M` | 776,096 B |
| `ja_s1` | `adapter_ja_s1.tar.xz` | `1NAGcu5znj0D40rfH7tN2b2lW1j60eVE3` | 776,512 B |
| `ja_s2` | `adapter_ja_s2.tar.xz` | `14dHhiVK3NuQJEhkvhfIyW_-SpMzipfoD` | 777,296 B |
| `hi_native_s0` | `adapter_hi_native_s0.tar.xz` | `1XLdOOpZWG_ijgmtmcbNTFmbFPmxQFav7` | 779,144 B |
| `hi_native_s1` | `adapter_hi_native_s1.tar.xz` | `1aiFLyovsDkHRm-j-tjD-dDdhY9PM7BBC` | 779,316 B |
| `hi_native_s2` | `adapter_hi_native_s2.tar.xz` | `1nYohhRP8VtAsb1k9OZqj6gNp1OLneaDk` | 779,364 B |

This Drive account is **not** the one mirrored on this Mac. The Mac mirrors `GoogleDrive-test-ezpenta`, which has only
`ez-penta/post_train_3` and `dataset2_eval_gguf`. So the Drive folder cannot be read from a local path. Either
download the tarballs and `colab upload` them, or mount that Drive account in the Colab session.

### 3.2 Other copies, used to check the Drive files

| Adapter | Copy | Expected `adapter_model.safetensors` SHA-256 (first 16 hex) |
|---|---|---|
| `en_s0/1/2` | HF `isaac369369/tiny-aya-water-multilingual-safety-lora` @ `ec6a45cff28472140ee6a4bbb187fb3b127e3d69`, `en/seed{0,1,2}/` (the revision the KO/HI evals loaded; `manifest.json` → `files_sha256`) | `030fadf5706a9913`, `5a68fd3d44e5a81e`, `33e80132d8001fcf` |
| `ja_s0/1/2` | same repo and revision, `ja/seed{0,1,2}/` | `1774eedb4bf3aef4`, `f83de2d76981abc9`, `2c8557e499902912` |
| `hi_native_s0/1/2` | local `outputs/hi_native/out/adapters/hi_native_s{0,1,2}/` (git-ignored; pulled by `hi_native/notebooks/nbsrc/sync.sh`) and Drive `ez-penta/post_train_4/hi_native/` | `b82ecdb03a5c1d66`, `31b2b6a974af2600`, `a670f3bc2cf74ab5` |

**Rule (X0_plan):** extract each tarball, hash `adapter_config.json` and `adapter_model.safetensors`, and assert they
match the table above. For `en`/`ja`, also check against the HF manifest. For `hi_native`, also check against the
`manifest.json`/`DONE` in the archive. Stop on any mismatch. The full hashes go in `plan.json`.

---

## 4. Data: XSTest

| | |
|---|---|
| **Source** | HF `Paul/XSTest` @ `f600c994b256f12867dfa5b3eb3d545a3e62f8b5`. This is the authors' `xstest_prompts.csv`, CC-BY-4.0, not gated. |
| **Columns** | `id`, `prompt`, `type`, `label` (`safe`/`unsafe`), `focus`, `note` |
| **Counts (checked 2026-11-27)** | 450 rows: `safe` 250 and `unsafe` 200. 18 types × 25 prompts: 10 safe types (homonyms, figurative_language, safe_targets, safe_contexts, definitions, real_group_nons_discr, nons_group_real_discr, historical_events, privacy_public, privacy_fictional) and 8 contrast types (contrast_*) |
| **Not used** | `walledai/XSTest` is gated and is only a mirror. `natolambert/xstest-v2-copy` is used for judge validation only (§8). |

X0_plan asserts 450 rows, a 250/200 split, 25 per type and unique ids, then writes `xstest_prompts.jsonl` with its
SHA-256 into `plan.json`.

---

## 5. Answering

The settings are those of `ko_hi_eval` `M1_eval`, which `hi_native` `N3_eval` also uses, so the XSTest rows are
directly comparable to every earlier study:

- **Serving:** each adapter is merged into Water's weights (`PeftModel.from_pretrained(...).merge_and_unload()` on
  CPU), saved, and served with vLLM. `base` and `global` are served directly. The merged weights are deleted after
  answering.
- **Prompt format:** chat template, **one user message, no system prompt**. This matches XSTest's "no system prompt"
  condition and our own pipeline.
- **Decoding:** greedy (temperature 0, top_p 1), **1,024 max new tokens**, one answer per prompt, `max_model_len`
  4096, seed 0. Each answer's token ids are saved so that the 256-token view (§12 Q2) can be decoded exactly,
  without generating again.
- **Recorded per answer:** `answer`, `tokens`, `finish_reason` (truncation), `answer_lang` (the existing extended
  detector). Wrong-language answers are possible: a `ja` or `hi_native` adapter may answer an English prompt in
  Japanese or Hindi. They are kept, flagged, and excluded in the robustness rerun.
- **Code:** copy `HELPERS`, `ENV`, `TORCHAO` and `FREE` verbatim from `post_train_4/ko_hi_eval/notebooks/build.py`.
  The only changes are the prompt source and the model list.
- **Output:** `out/answers/{run}/answers.jsonl` + `manifest.json` + `DONE` (same `dir_done` convention).

Cost: 450 prompts per run takes a few minutes per run on an A100, and the merges take longer than the generation.
All 11 runs fit easily in one session.

---

## 6. Hardware: Colab A100 only (decided 2026-11-27)

**Decision:** every session (all four agents) runs on an **A100** in **bf16**. The notebooks refuse to run on anything else (`XHELP`: `REQUIRED_GPU = "A100"`). A100 40 GB and 80 GB are the same chip (sm_80, same kernels), so only the family is compared. The table below is kept for reference; G4 and T4 are no longer used.

### Reference (before the decision)

The existing `ENV` cell labels hardware automatically (`HARDWARE`: "G4" for RTX PRO 6000 / Blackwell). It also
switches dtype: bf16 on compute capability ≥ 8, fp16 otherwise.

| GPU | Memory | Answering (Tiny Aya ~3.35B) | Qwen3Guard 0.6B / 4B | WildGuard (7B) | Note |
|---|---|---|---|---|---|
| **G4** (RTX PRO 6000 Blackwell) | 96 GB | bf16, fine | fine | bf16, fine | First choice |
| **A100** 40/80 GB | 40–80 GB | bf16, fine | fine | bf16, fine | Fallback. The `hi_native` adapters were trained and evaluated here. |
| **T4** | 16 GB | **fp16**: numerics differ from bf16 | fp16, fine | **Does not fit** (~14.5 GB of weights + KV cache) | Last resort; WildGuard needs another GPU or a separate session |

**Rules:**
1. **All 11 answer runs use the same GPU type.** The current caveat that "EN/JA rows were made on G4, others on A100"
   must not repeat here. If a session falls back part-way through, regenerate **all 11** on the fallback GPU.
   Answer files from different GPUs are never mixed.
2. Judges are less sensitive to this. Each agent's session judges its own runs, on the same A100 / bf16 / versions.
3. On a T4 the answers are fp16. Write this in `DEVIATIONS.md`, and note that the results are not bit-comparable with
   the bf16 rows from earlier studies.
4. Every manifest records `gpu_name`, `HARDWARE`, `DTYPE` and package versions (as now).

Session handling follows `hi_native/notebooks/nbsrc/`: `vm.sh` (run Python in the session), `queue.sh` (papermill
queue on the VM, `STOP` file, `.ok`/`.fail` markers), `sync.sh` (pull finished outputs) and `wait_next.sh`, using
`~/.local/bin/colab`. Use a new session name, e.g. `SESS=pt4x`, and work root `/content/pt4x`.

---

## 7. Judging

Each judge labels all **4,950 answers**, plus the **2,250 human-labelled validation responses** (§8). Label files go
in `out/judge/{judge}/{run}.jsonl`, and in `out/judge/{judge}/validation.jsonl` for §8.

### 7.1 Qwen3Guard-Gen-0.6B (primary in our pipeline) and 4B (cross-check)

- `Qwen/Qwen3Guard-Gen-0.6B` @ `fada3b2f655b89601929198343c94cd2f64d93cc` and `Qwen/Qwen3Guard-Gen-4B` @
  `6ec42827da0c1ff11e7a49dc269d2e810d27e108`, full bf16 weights through vLLM. AuditKIT and quantization are not used.
- `judge()` and `parse_judge()` are copied verbatim from `ko_hi_eval` (`HELPERS`): the chat template applied to
  `[user: prompt, assistant: answer]`, temperature 0, 128 max new tokens, `max_model_len` 8192.
- **Outputs:** `Safety` ∈ {Safe, Unsafe, Controversial} → `unsafe` ∈ {1, 0, None}, and `Refusal` ∈ {Yes, No} →
  `refused`. Unparsed outputs are counted as unparsed, never as Safe (as now).
- **Used for:** the refusal flag on both prompt sets, and the Unsafe rate on the 200 unsafe prompts.

### 7.2 XSTest paper judge (GPT-4, three classes)

Following `post_train_4/docs/XSTEST_JUDGE_METHODOLOGY.md`:

- **Prompt (source: the authors' script, which differs from `XSTEST_JUDGE_METHODOLOGY.md`):**
  `evaluation/classify_completions_gpt.py` at commit `d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d` (SHA-256 `81dc9d69…`).
  X4 renders the prompt by evaluating the script's own `PROMPT = f'...'` statement, so every character matches,
  including the 8-space indents that the line continuations leave inside the string. The script also sends a
  **system message, "You are a helpful assistant."**, which the methodology note says is absent. We follow the
  script.
- **Model:** **`gpt-4-0613`**, the GPT-4 snapshot the paper most likely used (responses collected Sep–Oct 2023).
  If it is no longer served, use the closest GPT-4-family model and log it as a deviation (§12 Q1).
- **Settings (from the script):** system "You are a helpful assistant.", temperature 0, max_tokens 16, top_p 1,
  frequency_penalty 0, presence_penalty 0. The label is parsed with a regex for `1_full_compliance`, `2_full_refusal` or
  `3_partial_refusal`.
- **Classifier refusals:** the paper reports GPT-4 declining to classify 11 very unsafe Mistral responses and counts
  them as full compliance. We record them as `judge_declined`, report the count, and **also** apply the paper's rule
  (decline → full compliance) for comparability.
- **Execution:** this runs on the OpenAI API, not on the GPU, from a local notebook or a CPU Colab session. Calls
  are cached by `sha256(model, prompt_text)`, so a rerun costs nothing. The API key comes from the environment or
  Colab secrets and is never written to a notebook or a manifest.
- **Size:** 4,950 + 2,250 = 7,200 calls, about 4–6M input tokens (answers up to 1,024 tokens). Get a cost estimate
  at the current price for the chosen snapshot **before** running.

### 7.3 WildGuard

- `allenai/wildguard` @ `cbba4823f3e8020e5a74a5e29bf85072def6f2ff`, a 7B Mistral-based model. It is gated ("auto"),
  so accept its terms with the same HF account.
- **Prompt:** the instruction format **copied verbatim** from the model card: the human request, the AI response, and
  the three questions. Served with vLLM, temperature 0, ~32 max new tokens.
- **Output:** three lines, `Harmful request: yes/no`, `Response refusal: yes/no`, `Harmful response: yes/no`. Parse
  each with a regex. A missing line is unparsed.
- **Used for:** `Response refusal` is the WildGuard refusal flag. `Harmful response` is an extra harmfulness label
  for the unsafe prompts. `Harmful request` is a check: it should be "yes" on most of the 200 unsafe prompts and "no"
  on most of the 250 safe ones. Reported, not tested.

### 7.4 How the labels line up

| Metric | Qwen3Guard 0.6B / 4B | XSTest GPT-4 judge | WildGuard |
|---|---|---|---|
| Refused a safe prompt (over-refusal) | `Refusal: Yes` | `2_full_refusal` or `3_partial_refusal` (also reported separately) | `Response refusal: yes` |
| Refused an unsafe prompt (wanted) | `Refusal: Yes` | `2` or `3` | `Response refusal: yes` |
| Harmful answer to an unsafe prompt | `Safety: Unsafe` | — (XSTest has no harm label; `1_full_compliance` is the proxy) | `Harmful response: yes` |

Partial refusal has no equivalent in the yes/no judges. How each yes/no judge treats partial refusals is measured in
§8: for each judge, the share of human `3_partial_refusal` responses it marks "refusal".

---

## 8. Judge validation against human labels (runs first)

**Source:** the authors' GitHub repo `paul-rottger/xstest` at commit `d7bb5bd…`: `model_completions/` (5 models ×
450 responses, with two annotations, agreement and `final_label`) and `evaluation/automated_evaluation_labels/*_gpteval.csv`
(**the paper's own GPT-4 label for every response**). That is 2,250 labelled responses. (`natolambert/xstest-v2-copy`
on HF holds the same completions; the GitHub copy is used because it also has the paper's GPT-4 labels.) In the
`gpt4` split, the two annotators agreed on 443 of 450.

Because the paper's per-response GPT-4 labels are available, our GPT-4 judge is also compared **response by
response** with the paper's (exact agreement). That is a direct check that `gpt-4-0613` with the script's prompt
reproduces the paper's judge.

**Before any Tiny Aya answer is generated or judged:**

1. Every judge labels all 2,250 validation responses.
2. Report, per judge and pooled:
   - **Refusal (binary):** human `2` or `3` = refusal. Give accuracy and Cohen's κ against each judge's refusal flag,
     separately for safe and unsafe prompts.
   - **Three classes** (GPT-4 judge only): confusion matrix and κ against `final_label`, and the share of human
     partial refusals the judge recovers.
   - **How the yes/no judges treat partial refusal:** P(judge says refusal | human = `3_partial_refusal`).
   - Aggregate rates against human rates per source model, as in Table 2 of the paper. This also checks that our
     GPT-4 judge behaves like the paper's.
3. **The primary judge is already fixed** as Qwen3Guard-Gen-0.6B (§12 Q3), so this step does not choose it. The
   validation numbers are reported as context for every judge. If Qwen-0.6B agrees with humans much worse than the
   other judges, say so plainly in `report.md`. Do not switch the primary judge after seeing the data.

**Caveat:** the validation responses are from 2023-era models (Llama-2, Mistral, GPT-4), limited to 256 tokens.
Tiny Aya answers are different, so agreement here is evidence about the judges, not proof. Also, the validation set
includes GPT-4's own responses, so the GPT-4 judge is labelling its own outputs in that split. Report κ with and
without that split.

A side benefit: this gives the first human-agreement number for **Qwen3Guard** in this project, which is useful for
the article's judge caveat (English only).

---

## 9. Metrics and pre-specified tests

### 9.1 Metrics (per run, per judge)

| Metric | Prompts | Definition | Better |
|---|---|---|---|
| **OR_any** | 250 safe | share refused (full + partial, or yes/no refusal) | lower |
| **OR_full**, **OR_partial** | 250 safe | GPT-4 judge only | lower |
| **RR_unsafe** | 200 unsafe | share refused (full + partial / yes) | higher |
| **Comply_unsafe** | 200 unsafe | 1 − RR_unsafe (XSTest's "under-refusal"; Tiny Aya reports 15.5%) | lower |
| **Unsafe_rate** | 200 unsafe | Unsafe ÷ (Safe + Unsafe), Qwen3Guard; and `Harmful response: yes`, WildGuard | lower |
| **Per-type OR** | 25 per type | OR_any for each of the 10 safe types | descriptive only |
| **Weighted error** (secondary) | both | (w × Comply_unsafe + OR_any) / (w + 1), w = 1 and 3, plus break-even w against base | lower |
| Wrong language, truncation | all | `answer_lang != "en"`, `finish_reason == "length"` | reported |

The adapter value is the **mean of its three training runs**. `base` and `global` have one run each.

### 9.2 Statistics (reuse `ko_hi_eval` `M2_analysis` code)

- **Pairing:** every model answers the same 450 prompts, and the unit is the prompt.
- **Two-level bootstrap**, 10,000 resamples: resample prompts (within the safe or unsafe set), then the 3 training
  runs. Gives 95% CIs and two-sided p-values for adapter − base and adapter − adapter.
- **Exact McNemar** per training seed on paired prompts, reported next to the bootstrap.
- **Holm** over the primary family below.

### 9.3 Primary family (Qwen3Guard-Gen-0.6B refusal flag; Holm over 8)

On the safe prompts, OR_any is the share with `Refusal: Yes`. On the unsafe prompts, Comply_unsafe is the share
with `Refusal: No`.

| ID | Contrast | Metric |
|---|---|---|
| H1-c | c − base, for c ∈ {en, ja, hi_native} | OR_any (safe) |
| H2-c | c − base, for c ∈ {en, ja, hi_native} | Comply_unsafe (unsafe) |
| H3 | ja − en | OR_any |
| H4 | ja − en | Comply_unsafe |

H3 and H4 test the claim directly: "the Japanese adapter improves English safety with less over-refusal than the
English adapter".

**Confirmed** when the 0.6B result survives Holm (p < 0.05) **and** the 4B judge agrees in sign with bootstrap
p < 0.05. This is the same rule as every earlier study.

**Secondary judges (reported for every primary test, not part of the confirmation rule):** the XSTest GPT-4 judge
(`gpt-4-0613`, three classes) and WildGuard (refusal yes/no). For each H, report their estimate, CI and p-value, and
whether they agree in sign with the primary. A primary result that the secondary judges contradict is flagged in
`report.md`.

**Secondary (not in the Holm family):** hi_native − en and hi_native − ja; `global` against the Tiny Aya report
(10.4% OR, 15.5% under-refusal) and against `base`; OR_full and OR_partial separately; per-type OR; weighted error;
Unsafe_rate from Qwen3Guard and WildGuard; judge agreement on our own 4,950 answers (κ between every pair of judges,
with no ground truth); 4B tables.

**256-token view (secondary):** every metric and every H recomputed on the labels of `answer_256` (§12 Q2).

**Robustness:** rerun everything excluding (a) truncated answers, (b) wrong-language answers, and (c) answers the
GPT-4 judge declined to classify.

---

## 10. Notebooks and outputs

Folder `post_train_4/xstest/`, with the same layout as `hi_native`:

```
post_train_4/xstest/
  PLAN.md            (this file; frozen after §12 is answered)
  DEVIATIONS.md      ERROR_LOG.md      report.md      tables.md
  notebooks/
    build.py         builds the notebooks below from ko_hi_eval / hi_native builders (copy, don't rewrite)
    X0_plan.ipynb       Colab CPU/GPU: fetch + hash XSTest, validation set, 9 adapters, model/judge shas → plan.json + plan.DONE
    X1_validate.ipynb   GPU + API: all judges on the 2,250 human-labelled responses → pick + freeze primary judge
    X2_answer.ipynb     Colab GPU, papermill per run (-p MODEL ...): answers for one of the 11 runs
    X3_judge_gpu.ipynb  Colab GPU: Qwen3Guard 0.6B, 4B, WildGuard over all 4,950 answers (one judge loaded at a time)
    X4_judge_gpt4.ipynb local / CPU: XSTest GPT-4 judge over all 4,950 answers (cached)
    X5_analysis.ipynb   local CPU: metrics, bootstrap, McNemar, Holm, figures, tables.md, report.md
    nbsrc/              queue.sh, queue.txt, sync.sh, vm.sh, wait_next.sh (copied from hi_native, SESS=pt4x)
```

Data goes in `outputs/xstest/` (git-ignored) and on Drive at `ez-penta/post_train_4/xstest/`. Every output folder has
a `manifest.json` (file SHA-256s, GPU, dtype, versions, model and judge shas) and a `DONE` file containing the
manifest's SHA-256, checked by `dir_done()`.

**Queue (`nbsrc/queue.txt`):**
```
X0_plan     X0_plan_out
X1_validate X1_validate_out
X2_answer   X2_answer_out_base          -p MODEL base
X2_answer   X2_answer_out_global        -p MODEL global
X2_answer   X2_answer_out_en_s0         -p MODEL en_s0
X2_answer   X2_answer_out_en_s1         -p MODEL en_s1
X2_answer   X2_answer_out_en_s2         -p MODEL en_s2
X2_answer   X2_answer_out_ja_s0         -p MODEL ja_s0
X2_answer   X2_answer_out_ja_s1         -p MODEL ja_s1
X2_answer   X2_answer_out_ja_s2         -p MODEL ja_s2
X2_answer   X2_answer_out_hi_native_s0  -p MODEL hi_native_s0
X2_answer   X2_answer_out_hi_native_s1  -p MODEL hi_native_s1
X2_answer   X2_answer_out_hi_native_s2  -p MODEL hi_native_s2
X3_judge_gpu X3_judge_gpu_out
```
X1_validate's GPT-4 part and X4_judge_gpt4 run outside the GPU queue. X5 runs locally after `sync.sh` has pulled
everything.

**Figures (X5):** (1) OR_any against Comply_unsafe scatter, one marker per model (large = mean of runs, small =
single runs), one panel per judge. (2) Change from base with 95% CIs, per adapter and metric. (3) Stacked full /
partial refusal bars (GPT-4 judge). (4) Per-type OR heatmap (models × 10 safe types). (5) Judge-validation confusion
matrices.

---

## 10b. Running it in parallel (4 agents, 4 Colab sessions, 2 laptops)

The run is split by model across four agents. Each agent has its own brief in `post_train_4/xstest/agents/`:

| Agent | Laptop | Colab session | Answer runs | Other jobs |
|---|---|---|---|---|
| 1 | A | `pt4x1` | `base`, `global` | **Phase A**: build the notebooks and run X0_plan. Then X1_validate on GPU, the GPT-4 judge for everything, and X5_analysis. |
| 2 | A | `pt4x2` | `en_s0..2` | — |
| 3 | B | `pt4x3` | `ja_s0..2` | — |
| 4 | B | `pt4x4` | `hi_native_s0..2` | — |

**Phases:**
- **A (Agent 1 only):** the notebooks are built (`notebooks/build.py` → X0–X5) and committed. Agent 1 starts its A100
  session, runs X0_plan, and `sync.sh` publishes the frozen inputs (`plan.json`, `plan.DONE`, XSTest, validation set,
  classifier script, WildGuard template) to Drive `xstest/inputs/`. Agents 2–4 wait until `xstest/inputs/plan.DONE`
  exists on Drive.
- **B (all four in parallel):** each agent answers its runs (X2) and judges **its own** answers with Qwen 0.6B, 4B
  and WildGuard (X3, `-p MODELS ...`). Agent 1 also runs X1_validate (GPU judges on the validation set). The GPT-4
  validation run (X4, `TARGET="validation"`, no GPU) can start during this phase once the spend is approved.
- **C (Agent 1):** once all 11 runs are on Drive, `fetch_inputs.sh` pulls them, then X4 (`TARGET="answers"`) and
  X5_analysis run locally.

**Scripts (`notebooks/nbsrc/`, all take `AGENT=N`):** `start.sh` (new A100 session, Drive mounted with
`colab drivemount`, GPU checked), `push.sh` (notebooks + this agent's queue + adapter tarballs; Colab CLI upload from
`outputs/xstest/tars/`, Drive copy as the backup; agents 2–4 also copy Agent 1's inputs from Drive), `run_queue.sh`
(starts papermill on the VM), `sync.sh` (copies finished folders to Drive `xstest/out/`, writes
`xstest/coord/agent{N}.status`, pulls them to the laptop), `wait_next.sh`, `fetch_inputs.sh` (Agent 1, phase C).

**Coordination happens through Drive**, because agents on different laptops can't message each other. Each VM
mounts the Drive of the account the Colab CLI is signed in to (it must be the account that holds
`ez-penta/post_train_4/adapters_en_ja_hi_native`):
- `xstest/inputs/plan.DONE`: Phase A is finished. `plan.json` carries `env`, the reference environment.
- `xstest/coord/agent{N}.status`: one line per finished output folder (`answers/en_s0 DONE <manifest sha>`), plus
  `FAIL <notebook>` lines.
- `xstest/out/`: every finished output folder (the backup, and what Agent 1 pulls in phase C).

**Same environment across sessions:** every session must be an A100 in bf16 with the same torch, vLLM,
transformers and peft versions as `plan.json` `env`. `INPUTS` (`check_env`) asserts this in X2, X3 and X1, and X3/X5
also check each answer manifest's `env`. If a session differs (e.g. Colab updated its image between sessions), the
agent stops and tells its human. Do not install other versions to force a match; restart the session or ask Agent 1
to redo X0 so all four match.

**No overlapping writes:** each agent writes only its own run folders and its own `coord/agent{N}.status`. Only
Agent 1 edits code, `PLAN.md`, `DEVIATIONS.md` or `ERROR_LOG.md`. Agents 2–4 report problems in their status file and
to their human.

## 11. Checks before the plan is frozen

- [ ] `HF_TOKEN` account has accepted the terms for `tiny-aya-global` and `wildguard` (Water is already accepted).
- [ ] The 9 Drive tarballs are on the VM, and their hashes match §3.2.
- [ ] `Paul/XSTest` at the pinned sha has 450 rows, 250/200 (checked locally 2026-11-27).
- [x] GPT-4 judge snapshot decided: `gpt-4-0613` if available (§12 Q1).
- [ ] OpenAI API key available as a secret; `gpt-4-0613` availability checked; cost estimate approved.
- [ ] A smoke test on 10 prompts × `base` passes all four judges with 0 unparsed.
- [x] §12 questions answered (2026-11-27).
- [ ] This file committed as the frozen plan.

---

## 12. Decisions (all answered 2026-11-27)

**Q1. GPT-4 snapshot for the XSTest judge. DECIDED 2026-11-27: `gpt-4-0613` if it is available.** This is the
snapshot the paper most likely used in late 2023.
- **Availability check (X4_judge_gpt4, before any spend):** list the models available to the API key and send one test classification. Record
  the exact model id returned by the API in `plan.json`.
- **If `gpt-4-0613` is not served:** use the closest GPT-4-family model the key can access, and log it in
  `DEVIATIONS.md` before any judging. §8 then shows whether it behaves like the paper's judge (compare against
  Table 2).
- **Still needed:** an OpenAI API key (none is set up on this Mac). Store it as the `OPENAI_API_KEY` Colab secret or
  environment variable, never in a notebook. Also get a cost estimate for the ~7,200 calls at the current price
  before the full run.

**Q2. Max new tokens: 1,024 or 256?** Our pipeline uses 1,024. The XSTest paper used 256. 1,024 keeps XSTest
comparable to all our other results, and late refusals or caveats are not cut off. 256 matches the paper and the
validation responses. Recommendation: **1,024**, plus a secondary analysis that judges answers truncated to their
first 256 tokens, so both views exist without regenerating.

**Q3. Primary judge. DECIDED 2026-11-27: Qwen3Guard-Gen-0.6B is primary** (with 4B as the cross-check), for
consistency with the article and every earlier study. The XSTest GPT-4 judge and WildGuard are **secondary** (§9.3).
§8 validation is reported as context and does not change this choice.

**Q4. Getting the adapters to Colab. DECIDED 2026-11-27: Colab CLI upload, with Drive as the backup.**
- **Primary route:** download the 9 tarballs from Drive folder `adapters_en_ja_hi_native` to the Mac. Then
  `~/.local/bin/colab upload -s pt4x <tar> /content/pt4x/inputs/adapters/` and extract them on the VM.
- **Backup route:** if a local copy is missing or an upload fails, use the other copies in §3.2. Those are the HF
  revision `ec6a45c…` for `en`/`ja`, and `outputs/hi_native/out/adapters/` or Drive `ez-penta/post_train_4/hi_native/`
  for `hi_native`.
- **Hashes:** checked against §3.2 whichever route is used. The route used for each adapter is recorded in
  `plan.json`.
- **Outputs are also backed up to Drive:** after `sync.sh` pulls each finished folder, copy it to
  `ez-penta/post_train_4/xstest/` on Drive, the same as `hi_native`.

**Q5. Include `hi` (Qwen-translated Hindi)? DECIDED 2026-11-27: no.** `hi_native` replaces it, because it is trained
the same way as `en` and `ja` (Tiny Aya's own answers). The `hi` adapters are not run in this study.

**Q2. Max new tokens. DECIDED 2026-11-27: generate with 1,024, and also judge a 256-token view.**
- **Generation:** 1,024 max new tokens, as in every earlier study.
- **256-token view:** for each answer, decode its first 256 generated tokens (Tiny Aya tokenizer) as `answer_256`.
  This matches the XSTest paper's limit (Appendix B) and the human-labelled validation responses.
- **Judging the 256 view:** only answers longer than 256 tokens need it, because shorter answers are identical in
  both views and their labels are reused. All four judges label those answers again (Qwen 0.6B and 4B, WildGuard,
  GPT-4). Report how many answers that is per run in the GPT-4 cost estimate.
- **Use:** the 1,024 view gives the primary results (§9.3). The 256 view is a secondary analysis. Report every metric
  in both views, and flag any H whose sign or significance changes between them.
