# Agent 1: setup, `base` + `global`, judge validation, GPT-4 judge, analysis

Laptop **A**, Colab session **`pt4x1`** (A100), work root `/content/pt4x1`. Read `post_train_4/xstest/PLAN.md` in
full first. It is the frozen plan, and this brief only says which parts are yours. §10b explains how the four agents
coordinate. All scripts are in `post_train_4/xstest/notebooks/nbsrc/`; run each one with `AGENT=1`.

You are the only agent that edits code, `PLAN.md`, `DEVIATIONS.md` and `ERROR_LOG.md`.

## 0. Before you start (laptop A, Colab account A)

Check each item below. If one is missing, ask your human to do it. Never type tokens or keys yourself, and never
print them.
- **Repo:** this laptop's `ez-penta` checkout, on branch `post-train-4/xstest-plan` (`git pull`).
- **Colab CLI:** `~/.local/bin/colab sessions` works. It is signed in to **account A**, which owns Drive
  `ez-penta/post_train_4`.
- **HF token as a file:** `test -f ~/.cache/huggingface/token`. The Colab CLI **cannot read Colab secrets**
  (`MASTER_SUMMARY.md`), so a token stored only in Colab secrets never reaches the VM. `push.sh` uploads this file
  to the VM instead. If it's missing, your human runs `hf auth login` with account A's token. That HF account must
  have accepted the terms for `CohereLabs/tiny-aya-water`, `CohereLabs/tiny-aya-global` and `allenai/wildguard`.
- **Two A100 sessions on one account:** Agents 1 and 2 both use account A. If `start.sh` fails because the account
  can't hold a second A100 session, stop and tell your human. The fallback is for Agent 2's runs to wait until
  Agent 1's session ends.
- **OpenAI key (Agent 1 only):** `test -f ~/.config/openai/api_key` (or `OPENAI_API_KEY` set in your shell). If
  it's missing, your human writes the key to that file (`chmod 600`). Only X4 uses it, on this laptop. No VM needs it.

## Phase A: setup (agents 2–4 wait for this)

The notebooks are already built (`notebooks/build.py` → `X0`–`X5`). The branch `post-train-4/xstest-plan` must be
committed and pushed so that laptop B can pull it.

1. **Tarballs:** put the 9 `adapter_*.tar.xz` from Drive `ez-penta/post_train_4/adapters_en_ja_hi_native` into
   `outputs/xstest/tars/` (the Colab CLI upload route). If they aren't there, `push.sh` copies them from the mounted
   Drive instead (the backup route).
2. `AGENT=1 nbsrc/start.sh`. This creates an A100 session, mounts Drive and checks the GPU. If no A100 is available,
   stop and tell your human.
3. `AGENT=1 nbsrc/push.sh`, then `AGENT=1 nbsrc/run_queue.sh`. Your queue (`queue_agent1.txt`) is X0_plan, then
   X1_validate, X2_answer `base` and `global`, and X3_judge_gpu for `base,global`.
4. When `X0_plan_out` finishes (`AGENT=1 nbsrc/wait_next.sh 0`), `sync.sh` publishes `plan.json` and the inputs to
   Drive `xstest/inputs/`. That releases agents 2–4. Tell your human that Phase A is done.

Checks in X0: Tiny Aya Water sha `8ddffb7…`, the WildGuard revision, all 9 adapter hashes (PLAN §3.2), XSTest 450 /
250 / 200, the validation set 2,250 rows, and the classifier script sha `81dc9d69…`. Any failure stops the queue.
Report it to your human, and fix it only if it is a code bug (log it in `ERROR_LOG.md`).

## Phase B: your runs (in parallel with agents 2–4)

- Keep syncing with `AGENT=1 nbsrc/wait_next.sh <n finished>` until `QUEUE DONE`.
- **GPT-4 validation (local, no GPU):** run `notebooks/X4_judge_gpt4.ipynb` with `TARGET="validation"`.
  - The first run, with `CONFIRM_SPEND=False`, only checks whether `gpt-4-0613` is served and prints a token
    estimate. `OPENAI_API_KEY` must be set in the environment.
  - Give your human the estimate (with the current price). Only after they approve, rerun with `CONFIRM_SPEND=True`.
  - If `gpt-4-0613` isn't served, log the substitute in `DEVIATIONS.md` and get approval before setting
    `GPT_MODEL` and `SUBSTITUTE_OK=True`.

## Phase C: after all 11 runs are on Drive

1. Check Drive `xstest/coord/agent{1,2,3,4}.status`: every `answers/<run>` and `judge_gpu/<run>` must show `DONE`,
   with no `FAIL` lines.
2. `AGENT=1 nbsrc/fetch_inputs.sh` pulls every agent's folders from Drive into `outputs/xstest/out/`.
3. `X4_judge_gpt4` with `TARGET="answers"`: about 4,950 full answers plus the 256-token views of long answers. Get
   approval for the estimate first, as above.
4. `X5_analysis` (local). This writes `post_train_4/xstest/tables.md`, `report.md` and figures under
   `outputs/xstest/out/analysis/figures/`. It refuses any run whose answer manifest has a different `env` from
   `plan.json`.
5. Commit `tables.md`, `report.md` and the executed notebooks. Tell your human what is confirmed. Write the narrative
   only if they ask.

## Stop and ask your human if

- no A100 is available, or a session's environment differs from `plan.json` `env`;
- any hash check fails, any judge has unparsed outputs, or a notebook errors in a way that isn't a clear code bug;
- the GPT-4 cost estimate needs approval, or `gpt-4-0613` is unavailable.
