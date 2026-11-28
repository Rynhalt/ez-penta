# post_train_4 / polyrefuse: error log

Both errors happened during `prep`, before any model answered. No outputs were affected.

1. **21:37, 404 on `harmless_test_translated_zh.json`.** PolyRefuse has no Chinese harmless *test* file at commit
   `985169d`. Fixed by using the Chinese harmless *val* file (DEVIATIONS #6).
2. **21:42, `KeyError: 'instruction_translated'`.** The Chinese val file stores Chinese text in `instruction` and has
   no English original. Fixed by taking the text as-is; those 200 prompts skip the LaBSE check (nothing to compare).
