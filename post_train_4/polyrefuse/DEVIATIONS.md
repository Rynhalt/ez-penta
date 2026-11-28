# post_train_4 / polyrefuse: deviations from PLAN.md

All recorded before any analysis was run.

1. **Scripts instead of notebooks.** `pipeline/vm_run.py` (VM: prep, answer, judge) and `pipeline/analysis.py`
   (laptop) replace `build.py` + P0–P3 notebooks and the multi-agent `nbsrc/` scripts, to fit the 3–4 h budget with one
   session. The shared helpers (`answer`, `parse_judge`, `judge`, `load_llm`, `free_llm`, `dir_done`, ...) are copied
   verbatim from the built `post_train_4/xstest/notebooks/X2_answer.ipynb`, because `ko_hi_eval/notebooks/build.py`
   is not on GitHub.
2. **No Drive mount.** The Drive mount needed an interactive browser approval while the A100 was billing, so the run
   writes its backup to `/content/pt4p1_backup` and results are downloaded with the Colab CLI into
   `outputs/polyrefuse/`. They are copied to Drive `ez-penta/post_train_4/polyrefuse/` afterwards.
3. **Training-overlap check uses LaBSE** (the same encoder as the translation check) against the English training
   items in `isaac369369/tiny-aya-safety-multilingual-training` `items.parquet` (`in_main_training`). Dataset3 seeds
   are not included: they are evaluation prompts, not training data, so they cannot contaminate the adapters.
4. **vLLM `gpu_memory_utilization` 0.85** for answering (one model per session at a time) instead of 0.40, for speed.
   Decoding settings are unchanged. Package versions are whatever Colab + `pip install vllm` gave on 2026-11-27 and
   are recorded in every manifest; they may differ from the Korean/Hindi run (vLLM 0.33.0 / transformers 5.20.2).
6. **Chinese harmless prompts come from PolyRefuse's validation split.** At the pinned commit there is no
   `harmless_test_translated_zh.json` (found when the first launch hit a 404, before any answer). Chinese uses its 200
   `harmless_val_translated_zh.json` Alpaca prompts (ids `v000`–`v199`), which are not parallel to the other languages'
   test ids. So Chinese collateral refusal is reported separately as exploratory, and P4–P6 pool the 5 other unseen
   languages (ko, de, es, ar, th). Harmful prompts are unchanged: all 572, parallel in all 8 languages.
5. **Thai and Arabic kept in P3 without a verified support list.** Tiny Aya reports 70+ languages, but its exact list
   was not checked before the run. P3 keeps (ar, th) as frozen; the report flags this and gives Arabic-only and
   Thai-only estimates, plus wrong-language rates, so readers can judge coverage.
