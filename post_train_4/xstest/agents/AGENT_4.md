# Agent 4: `hi_native_s0..2` (Hindi, Tiny Aya-written adapters)

Laptop **B**, Colab session **`pt4x4`** (A100), work root `/content/pt4x4`. Read `post_train_4/xstest/PLAN.md`
in full first. It is the frozen plan, and this brief only says which parts are yours. §10b explains how the four
agents coordinate. All scripts are in `post_train_4/xstest/notebooks/nbsrc/`; run each one with `AGENT=4`.

**Do not edit code, `PLAN.md`, `DEVIATIONS.md` or `ERROR_LOG.md`.** Only Agent 1 does. Your scripts write only your
own run folders and `xstest/coord/agent4.status` on Drive.

## 0. Before you start (laptop B, Colab account B)

Check each item below. If one is missing, ask your human to do it. Never type tokens or keys yourself, and never
print them.
- **Repo:** `git clone https://github.com/Rynhalt/ez-penta.git`, then `git switch post-train-4/xstest-plan`. Or
  `git pull` if it's already cloned. The scripts find the repo root by themselves.
- **Colab CLI:** `~/.local/bin/colab sessions` works, signed in to **account B**.
- **Drive:** account A has shared `ez-penta` with account B as an **Editor**. Shared folders don't appear in a
  mounted Drive by themselves, so in Drive on the web (account B), add a shortcut: right-click `ez-penta` in
  "Shared with me", then Organize, then Add shortcut, and put it in My Drive. The VM then sees
  `/content/drive/MyDrive/ez-penta/post_train_4`. `start.sh` checks this, and checks that it can write.
- **HF token as a file:** `test -f ~/.cache/huggingface/token`. The Colab CLI **cannot read Colab secrets**
  (`MASTER_SUMMARY.md`), so the token in account B's Colab secrets never reaches the VM. `push.sh` uploads this file
  instead. If it's missing, your human runs `hf auth login` with account B's token. That HF account must have
  accepted the terms for `CohereLabs/tiny-aya-water` and `allenai/wildguard`.
- **OpenAI key:** not needed on this laptop. Only Agent 1 calls GPT-4.
- **Two A100 sessions on one account:** Agents 3 and 4 both use account B. If `start.sh` fails because the account
  can't hold a second A100 session, stop and tell your human.
- **Same environment as account A:** your sessions must match Agent 1's `plan.json` `env` (A100, bf16,
  torch/vLLM/transformers/peft versions). A different Colab account usually gets the same image, but if X2's check
  fails, stop and tell your human. Don't install other versions.

## 1. Start your session

1. **Tarballs (optional):** put `adapter_hi_native_s0.tar.xz`, `adapter_hi_native_s1.tar.xz` and `adapter_hi_native_s2.tar.xz`
   from Drive `ez-penta/post_train_4/adapters_en_ja_hi_native` into `outputs/xstest/tars/` (the Colab CLI upload
   route). Otherwise `push.sh` copies them from the mounted Drive (the backup route).
2. `AGENT=4 nbsrc/start.sh`. This creates an A100 session, mounts Drive and checks the GPU. If you can't get an
   A100, **stop** and tell your human. Never run on another GPU.

## 2. Wait for Agent 1's Phase A

`push.sh` needs Agent 1's frozen inputs on Drive (`ez-penta/post_train_4/xstest/inputs/plan.DONE`). If it stops with
"Phase A not published yet", wait about 5 minutes and retry. Check with your human if it takes more than about an hour.

## 3. Run your queue

`AGENT=4 nbsrc/push.sh`, then `AGENT=4 nbsrc/run_queue.sh`. Your queue (`queue_agent4.txt`):
```
X2_answer    X2_answer_out_hi_native_s0  -p MODEL hi_native_s0
X2_answer    X2_answer_out_hi_native_s1  -p MODEL hi_native_s1
X2_answer    X2_answer_out_hi_native_s2  -p MODEL hi_native_s2
X3_judge_gpu X3_judge_gpu_out_agent4  -p MODELS hi_native_s0,hi_native_s1,hi_native_s2
```
- **X2:** the first cells check that `plan.DONE` matches `plan.json`, that this session matches `plan.json` `env`
  (A100, bf16, torch/vLLM/transformers/peft versions), and that each adapter tarball and file hash matches. Any
  mismatch stops the queue.
- **X3:** runs Qwen3Guard-0.6B, Qwen3Guard-4B and WildGuard on your 3 × 450 answers, for both the full and 256-token
  views. WildGuard is gated, so the HF token account must have accepted its terms.

## 4. Hand back

Run `AGENT=4 nbsrc/wait_next.sh <n finished>` repeatedly until `QUEUE DONE`. Each sync copies finished folders to
Drive `xstest/out/`, updates `xstest/coord/agent4.status`, and pulls them to `outputs/xstest/out/` on this laptop.
When `answers/<run>` and `judge_gpu/<run>` show `DONE` for all three runs, tell your human and stop the Colab
session. You don't run GPT-4 judging or the analysis; Agent 1 does.

## Stop and ask your human if

- no A100 is available, or the environment check fails (e.g. Colab changed package versions);
- a hash check fails, a judge has unparsed outputs, or a notebook errors. Don't change the code; report it to your
  human so Agent 1 can fix it.
