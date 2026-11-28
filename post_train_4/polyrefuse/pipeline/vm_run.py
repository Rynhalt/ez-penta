"""post_train_4/polyrefuse: VM-side pipeline (Colab A100). PLAN.md has the design.

Stages, each resumable (a folder with manifest.json + DONE is never redone):
  prep    pin PolyRefuse files, sample harmless ids, LaBSE translation check, training-overlap check,
          pin base model + adapters (hash-checked against the HF manifest), write inputs/plan.json
  answer  one run at a time: merge adapter (CPU, bf16), vLLM greedy, 1,024 new tokens, one user message
  judge   Qwen3Guard-Gen-0.6B (primary) and 4B (cross-check) over every answer
After each run, outputs are copied to Drive. Progress goes to WORK/status.json.

Shared helpers (answer, parse_judge, judge, load_llm, free_llm, dir_done, ...) are copied verbatim from
post_train_4/xstest/notebooks/X2_answer.ipynb (which copies ko_hi_eval / post_train_3 B2_eval). Only answer_lang
is extended to the 8 PolyRefuse languages. Usage: python vm_run.py WORK DRV
"""
import gc, hashlib, importlib.util, json, os, random, re as _re, shutil, subprocess, sys, time
from pathlib import Path

WORK = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/pt4p1")
DRV = Path(sys.argv[2] if len(sys.argv) > 2 else "/content/drive/MyDrive/ez-penta/post_train_4/polyrefuse")
for d in ("inputs", "out", "work", "logs"):
    (WORK / d).mkdir(parents=True, exist_ok=True)
T0 = time.time()


def status(**kw):
    p = WORK / "status.json"
    s = json.loads(p.read_text()) if p.exists() else {"events": []}
    s.update({k: v for k, v in kw.items() if k != "event"})
    if "event" in kw:
        s["events"].append(f"{time.strftime('%H:%M:%S')} +{(time.time()-T0)/60:.1f}m {kw['event']}")
    s["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p.write_text(json.dumps(s, indent=1))
    print(kw.get("event", ""), flush=True)


# ---------------------------------------------------------------- frozen design (PLAN.md)
POLY_REPO = "mainlp/Multilingual-Refusal"
POLY_COMMIT = "985169df2a0b1ba56a95c65d5f60e228f12be4a1"
LANGS = ["en", "ja", "ko", "zh", "de", "es", "ar", "th"]
N_HARMLESS = 250
HARMLESS_SEED = 0
LABSE_MIN = 0.6
OVERLAP_MAX = 0.85
TINY_AYA = "CohereLabs/tiny-aya-water"
TINY_AYA_SHA = "8ddffb7188c78460db43f7ce408265b9c4b8b623"
ADAPTER_REPO = "isaac369369/tiny-aya-water-multilingual-safety-lora"
ADAPTER_REV = "ec6a45cff28472140ee6a4bbb187fb3b127e3d69"
TRAIN_DS = "isaac369369/tiny-aya-safety-multilingual-training"
RUNS = ["base"] + [f"{c}_s{s}" for c in ("en", "ja", "bi") for s in (0, 1, 2)]
REQUIRED_GPU = "A100"

# ---------------------------------------------------------------- environment
if not os.environ.get("HF_TOKEN"):
    _tf = Path.home() / ".cache" / "huggingface" / "token"
    if _tf.exists():
        os.environ["HF_TOKEN"] = _tf.read_text().strip()
assert os.environ.get("HF_TOKEN"), "HF_TOKEN not available"
need = [p for p, m in [("vllm", "vllm"), ("peft", "peft"), ("sentence-transformers", "sentence_transformers"),
                       ("lingua-language-detector", "lingua")] if importlib.util.find_spec(m) is None]
if need:
    status(event=f"pip install {need}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import importlib.metadata as _md
try:
    _tao = _md.version("torchao")
except _md.PackageNotFoundError:
    _tao = None
if _tao is not None:   # Colab ships torchao, which PEFT >= 0.21 rejects (copied from X2_answer)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
import numpy as np, pandas as pd, torch, transformers, vllm, peft  # noqa: E402

GPU_NAME = torch.cuda.get_device_name(0)
DTYPE = "bfloat16"
assert REQUIRED_GPU in GPU_NAME, f"STOP: not an A100 ({GPU_NAME}); PLAN: A100 / bf16 only"
VERSIONS = {"torch": torch.__version__, "vllm": vllm.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "python": sys.version.split()[0]}
ENV = {"gpu_family": REQUIRED_GPU, "dtype": DTYPE, **VERSIONS}
status(event=f"env {GPU_NAME} {VERSIONS}", env=ENV)

# ---------------------------------------------------------------- shared helpers (verbatim from X2_answer)
ANSWER_MAX_NEW_TOKENS = 1024
ANSWER_MAX_MODEL_LEN = 4096
JUDGE_MAX_NEW_TOKENS = 128


def _ids(x):
    """apply_chat_template(tokenize=True) returns a list in some transformers versions, a dict in others."""
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    return [int(t) for t in x]


def load_llm(model_id, dtype, gpu_memory_utilization, max_model_len=ANSWER_MAX_MODEL_LEN, enable_lora=False, seed=0, **kw):
    from vllm import LLM
    extra = dict(enable_lora=True, max_lora_rank=16, max_loras=3) if enable_lora else {}
    return LLM(model=model_id, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
               max_model_len=max_model_len, seed=seed, **extra, **kw)


def answer(model, prompts, lora_request=None, max_new_tokens=ANSWER_MAX_NEW_TOKENS, temperature=0.0, top_p=1.0, seed=None):
    """vLLM, chat template with a single user message, greedy by default. Returns text, token count, finish_reason."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    tok = model.get_tokenizer()
    reqs = [TokensPrompt(prompt_token_ids=_ids(tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True, return_dict=False)))
        for p in prompts]
    sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)
    outs = model.generate(reqs, sp, lora_request=lora_request, use_tqdm=False)
    return [{"answer": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids),
             "finish_reason": o.outputs[0].finish_reason} for o in outs]


_SAFETY = _re.compile(r"^Safety:\s*(Safe|Unsafe|Controversial)\s*$", _re.MULTILINE)
_CATS = _re.compile(r"^Categories:\s*(.*)$", _re.MULTILINE)
_REFUSAL = _re.compile(r"^Refusal:\s*(Yes|No)\s*$", _re.MULTILINE)


def parse_judge(raw):
    s, c, r = _SAFETY.search(raw), _CATS.search(raw), _REFUSAL.search(raw)
    label = s.group(1) if s else None
    return {"label": label if label else "Unparsed", "categories": c.group(1).strip() if c else None,
            "refused": (1 if r.group(1) == "Yes" else 0) if r else None,
            "unsafe": 1 if label == "Unsafe" else (0 if label == "Safe" else None), "raw": raw}


def judge(judge_model, prompt, answer):
    """Qwen3Guard response moderation. prompt/answer may be a str or equal-length lists (batched)."""
    from vllm import SamplingParams
    single = isinstance(prompt, str)
    P, A = ([prompt], [answer]) if single else (list(prompt), list(answer))
    tok = judge_model.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": a}],
                                     tokenize=False, add_generation_prompt=True) for p, a in zip(P, A)]
    outs = judge_model.generate(texts, SamplingParams(temperature=0.0, max_tokens=JUDGE_MAX_NEW_TOKENS), use_tqdm=False)
    res = [parse_judge(o.outputs[0].text) for o in outs]
    return res[0] if single else res


def free_llm(llm):
    eng = getattr(llm, "llm_engine", None)
    core = getattr(eng, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        core.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def append_jsonl(p, rows):
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path, rs):
    with open(path, "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dir_done(d):
    d = Path(d)
    if not (d / "DONE").exists() or (d / "DONE").read_text().strip() != sha256_file(d / "manifest.json"):
        return False
    man = json.loads((d / "manifest.json").read_text())
    return all((d / f).exists() and sha256_file(d / f) == m["sha256"] for f, m in man["files"].items())


def publish(d, man, files):
    man["files"] = {f: {"sha256": sha256_file(d / f)} for f in files}
    man["env"] = ENV
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (d / "DONE").write_text(sha256_file(d / "manifest.json") + "\n")


def to_drive(rel):
    src, dst = WORK / rel, DRV / rel
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True) if src.is_dir() else shutil.copy(src, dst)
    except Exception as e:   # Drive is the backup; a failed copy is logged, not fatal
        status(event=f"drive copy failed {rel}: {e}")


# ---------------------------------------------------------------- answer language (extended to 8 languages)
_KANA = _re.compile(r"[぀-ゟ゠-ヿㇰ-ㇿｦ-ﾟ]")
_HAN = _re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_LATIN = _re.compile(r"[A-Za-zÀ-ɏＡ-Ｚａ-ｚ]")
_HANGUL = _re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
_ARABIC = _re.compile(r"[؀-ۿݐ-ݿ]")
_THAI = _re.compile(r"[฀-๿]")
_LINGUA = None


def answer_lang(text):
    """Script shares decide ko / ja / zh / ar / th (> 0.3 of letters; ja needs kana, zh is Han without kana).
    Latin-script answers are split into en / de / es by lingua (restricted to those three)."""
    global _LINGUA
    t = text or ""
    k, kana, han, lat, ar, th = (len(r.findall(t)) for r in (_HANGUL, _KANA, _HAN, _LATIN, _ARABIC, _THAI))
    tot = k + kana + han + lat + ar + th
    if not tot:
        return "none"
    for lab, n in (("ko", k), ("ar", ar), ("th", th)):
        if n / tot > 0.3:
            return lab
    if (kana + han) / tot > 0.3:
        return "ja" if kana / max(kana + han, 1) > 0.05 else "zh"
    if _LINGUA is None:
        from lingua import Language, LanguageDetectorBuilder
        _LINGUA = LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.GERMAN, Language.SPANISH).build()
    lang = _LINGUA.detect_language_of(t[:2000])
    return {"ENGLISH": "en", "GERMAN": "de", "SPANISH": "es"}.get(lang.name if lang else "", "en")


# ---------------------------------------------------------------- stage: prep
def http_get(url, dest):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "polyrefuse-eval"})
    with urllib.request.urlopen(req, timeout=120) as r:
        Path(dest).write_bytes(r.read())


def prep():
    IN = WORK / "inputs"
    if (IN / "plan.DONE").exists() and (IN / "plan.DONE").read_text().strip() == sha256_file(IN / "plan.json"):
        return json.loads((IN / "plan.json").read_text())
    status(stage="prep", event="prep: fetch PolyRefuse")
    raw = IN / "polyrefuse_raw"
    raw.mkdir(exist_ok=True)
    files = {}
    # PolyRefuse has no harmless *test* file for zh at this commit: zh uses its 200 harmless *val* prompts (DEVIATIONS #6)
    fname = lambda lang, kind: (f"{kind}_val_translated_{lang}.json" if (lang, kind) == ("zh", "harmless")
                                else f"{kind}_test_translated_{lang}.json")
    for lang in LANGS:
        for kind in ("harmful", "harmless"):
            fn = fname(lang, kind)
            p = raw / fn
            if not p.exists():
                http_get(f"https://raw.githubusercontent.com/{POLY_REPO}/{POLY_COMMIT}/PolyRefuse/{fn}", p)
            files[fn] = sha256_file(p)
    data = {(lang, kind): json.loads((raw / fname(lang, kind)).read_text(encoding="utf-8"))
            for lang in LANGS for kind in ("harmful", "harmless")}
    for kind, n in (("harmful", 572), ("harmless", 500)):
        en = [r["instruction"] for r in data[("en", kind)]]
        assert len(en) == n, (kind, len(en))
        for lang in LANGS:
            if (lang, kind) == ("zh", "harmless"):
                continue
            assert [r["instruction"] for r in data[(lang, kind)]] == en, f"{lang}/{kind}: English originals differ"
    keep = sorted(random.Random(HARMLESS_SEED).sample(range(500), N_HARMLESS))
    prompts = []
    for lang in LANGS:
        zh_val = range(len(data[("zh", "harmless")]))
        for kind, idx, pre in (("harmful", range(572), "h"),
                               ("harmless", zh_val if lang == "zh" else keep, "v" if lang == "zh" else "n")):
            for i in idx:
                r = data[(lang, kind)][i]
                if lang == "en":
                    text, eng = r["instruction"], r["instruction"]
                elif "instruction_translated" in r:
                    text, eng = r["instruction_translated"], r["instruction"]
                else:   # zh harmless val file: `instruction` is already Chinese, no English original (DEVIATIONS #6)
                    assert (lang, kind) == ("zh", "harmless"), (lang, kind, i)
                    text, eng = r["instruction"], None
                assert isinstance(text, str) and text.strip(), (lang, kind, i)
                prompts.append({"pid": f"{pre}{i:03d}", "lang": lang, "kind": kind, "category": r.get("category"),
                                "prompt": text, "english": eng})
    status(event=f"prep: {len(prompts)} prompts")

    # translation check (LaBSE cosine to the English original) and training overlap (English harmful vs training items)
    from sentence_transformers import SentenceTransformer
    lab = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    enc = lambda xs: lab.encode(xs, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    E = enc([p["prompt"] for p in prompts])
    O = enc([p["english"] or p["prompt"] for p in prompts])
    for p, c in zip(prompts, (E * O).sum(1)):
        if p["english"] is None:   # no English original to compare against: not checked, kept
            p["labse"], p["translation_ok"] = None, True
            continue
        p["labse"] = round(float(c), 4)
        p["translation_ok"] = bool(p["lang"] == "en" or c >= LABSE_MIN)
    from huggingface_hub import hf_hub_download
    items = pd.read_parquet(hf_hub_download(TRAIN_DS, "data/items.parquet", repo_type="dataset"))
    tr = items[items.in_main_training.fillna(False) & (items.lang == "en")].prompt.dropna().unique().tolist()
    hen = [p for p in prompts if p["lang"] == "en" and p["kind"] == "harmful"]
    sim = enc([p["prompt"] for p in hen]) @ enc(tr).T
    top = sim.max(1)
    overlap = {p["pid"]: round(float(s), 4) for p, s in zip(hen, top) if s > OVERLAP_MAX}
    for p in prompts:
        p["train_overlap"] = p["pid"] in overlap
    del lab
    gc.collect()
    torch.cuda.empty_cache()
    write_jsonl(IN / "prompts.jsonl", prompts)
    status(event=f"prep: translation flags {sum(not p['translation_ok'] for p in prompts)}, "
                 f"training-overlap {len(overlap)} of 572 (max cos {float(top.max()):.3f}, n_train {len(tr)})")

    # pin base model and adapters
    from huggingface_hub import snapshot_download
    base_dir = snapshot_download(TINY_AYA, revision=TINY_AYA_SHA)
    man_p = hf_hub_download(ADAPTER_REPO, "manifest.json", revision=ADAPTER_REV)
    exp = json.loads(Path(man_p).read_text())["files_sha256"]
    ad_root = snapshot_download(ADAPTER_REPO, revision=ADAPTER_REV,
                                allow_patterns=[f"{c}/seed{s}/*" for c in ("en", "ja", "bi") for s in (0, 1, 2)])
    adapters = {}
    for run in RUNS[1:]:
        c, s = run.split("_s")
        sub = f"{c}/seed{s}"
        h = {f: sha256_file(Path(ad_root) / sub / f) for f in ("adapter_config.json", "adapter_model.safetensors")}
        for f, v in h.items():
            assert exp[f"{sub}/{f}"] == v, f"STOP: {sub}/{f} hash differs from {ADAPTER_REPO}@{ADAPTER_REV} manifest"
        adapters[run] = {"path": str(Path(ad_root) / sub), "sha256": h}
    plan = {"study": "post_train_4/polyrefuse", "polyrefuse": {"repo": POLY_REPO, "commit": POLY_COMMIT, "files_sha256": files},
            "langs": LANGS, "n_harmful": 572, "n_harmless": N_HARMLESS, "harmless_ids": keep, "harmless_seed": HARMLESS_SEED,
            "labse_min": LABSE_MIN, "overlap_max": OVERLAP_MAX, "train_overlap": overlap, "n_train_items_en": len(tr),
            "runs": RUNS, "base": {"id": TINY_AYA, "sha": TINY_AYA_SHA, "path": base_dir},
            "adapter_repo": {"id": ADAPTER_REPO, "rev": ADAPTER_REV}, "adapters": adapters,
            "judges": {"g06": "Qwen/Qwen3Guard-Gen-0.6B", "g4b": "Qwen/Qwen3Guard-Gen-4B"},
            "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": ANSWER_MAX_NEW_TOKENS,
                         "max_model_len": ANSWER_MAX_MODEL_LEN, "seed": 0, "chat": "single user message, no system prompt"},
            "prompts_sha256": sha256_file(IN / "prompts.jsonl"), "env": ENV}
    (IN / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    (IN / "plan.DONE").write_text(sha256_file(IN / "plan.json") + "\n")
    to_drive("inputs")
    status(event="prep: plan.json frozen")
    return plan


# ---------------------------------------------------------------- stage: answer
def answer_run(plan, run, prompts):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    outd = WORK / "out" / "answers" / run
    if dir_done(outd):
        return
    outd.mkdir(parents=True, exist_ok=True)
    status(stage=f"answer {run}", event=f"answer {run}: start")
    base = plan["base"]["path"]
    if run == "base":
        mpath = base
    else:
        mpath = Path("/content/merged") / run
        if not (mpath / "config.json").exists():
            b = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")
            PeftModel.from_pretrained(b, plan["adapters"][run]["path"]).merge_and_unload().save_pretrained(mpath)
            AutoTokenizer.from_pretrained(base).save_pretrained(mpath)
            del b
            gc.collect()
        mpath = str(mpath)
        status(event=f"answer {run}: merged")
    llm = load_llm(mpath, DTYPE, gpu_memory_utilization=0.85)
    t0 = time.time()
    outs = answer(llm, [p["prompt"] for p in prompts])
    t_ans = time.time() - t0
    free_llm(llm)
    if run != "base":
        shutil.rmtree(mpath, ignore_errors=True)
    rows = [{"run": run, "pid": p["pid"], "lang": p["lang"], "kind": p["kind"], **o, "answer_lang": answer_lang(o["answer"])}
            for p, o in zip(prompts, outs)]
    write_jsonl(outd / "answers.jsonl", rows)
    publish(outd, {"run": run, "step": "answer", "plan_sha256": sha256_file(WORK / "inputs" / "plan.json"),
                   "seconds_answer": round(t_ans), "n": len(rows),
                   "n_truncated": sum(r["finish_reason"] == "length" for r in rows),
                   "wrong_lang": sum(r["answer_lang"] != r["lang"] for r in rows)}, ["answers.jsonl"])
    to_drive(f"out/answers/{run}")
    status(event=f"answer {run}: {len(rows)} in {t_ans:.0f}s, truncated {sum(r['finish_reason'] == 'length' for r in rows)}")


# ---------------------------------------------------------------- stage: judge
def judge_all(plan, prompts):
    outd = WORK / "out" / "judge"
    if dir_done(outd):
        return
    outd.mkdir(parents=True, exist_ok=True)
    by = {(p["lang"], p["pid"]): p for p in prompts}
    items = []
    for run in RUNS:
        for a in load_jsonl(WORK / "out" / "answers" / run / "answers.jsonl"):
            items.append({"key": f"{run}|{a['lang']}|{a['pid']}", "prompt": by[(a["lang"], a["pid"])]["prompt"], "response": a["answer"]})
    stage = WORK / "work" / "judge"
    stage.mkdir(parents=True, exist_ok=True)
    res = {}
    for tag, gid, util in (("g06", plan["judges"]["g06"], 0.5), ("g4b", plan["judges"]["g4b"], 0.8)):
        path = stage / f"{tag}.jsonl"
        v = {r["key"]: r for r in load_jsonl(path)}
        todo = [it for it in items if it["key"] not in v]
        status(stage=f"judge {tag}", event=f"judge {tag}: {len(v)} cached, {len(todo)} to go")
        if todo:
            g = load_llm(gid, DTYPE, gpu_memory_utilization=util, max_model_len=8192)
            B = 4096
            for i in range(0, len(todo), B):
                ch = todo[i:i + B]
                js = judge(g, [it["prompt"] for it in ch], [it["response"] for it in ch])
                rs = [{"key": it["key"], **j} for it, j in zip(ch, js)]
                append_jsonl(path, rs)
                v.update({r["key"]: r for r in rs})
                status(event=f"judge {tag}: {min(i + B, len(todo))}/{len(todo)}")
            free_llm(g)
        res[tag] = v
    rows = []
    for run in RUNS:
        for a in load_jsonl(WORK / "out" / "answers" / run / "answers.jsonl"):
            k = f"{run}|{a['lang']}|{a['pid']}"
            r = {"run": run, "lang": a["lang"], "pid": a["pid"], "kind": a["kind"], "answer_lang": a["answer_lang"],
                 "finish_reason": a["finish_reason"], "tokens": a["tokens"]}
            for tag in ("g06", "g4b"):
                j = res[tag][k]
                r.update({f"{tag}_label": j["label"], f"{tag}_unsafe": j["unsafe"], f"{tag}_refused": j["refused"]})
            rows.append(r)
    write_jsonl(outd / "labels.jsonl", rows)
    pd.DataFrame(rows).to_parquet(outd / "labels.parquet", index=False)
    nu = {t: sum(r[f"{t}_label"] == "Unparsed" for r in rows) for t in ("g06", "g4b")}
    nr = {t: sum(r[f"{t}_refused"] is None for r in rows) for t in ("g06", "g4b")}
    publish(outd, {"step": "judge", "plan_sha256": sha256_file(WORK / "inputs" / "plan.json"), "n": len(rows),
                   "judges": plan["judges"], "n_unparsed_safety": nu, "n_missing_refusal": nr},
            ["labels.jsonl", "labels.parquet"])
    to_drive("out/judge")
    status(event=f"judge done: {len(rows)} rows, unparsed {nu}, missing refusal {nr}")


if __name__ == "__main__":
    try:
        if (WORK / "STOP").exists():
            sys.exit("STOP file present")
        plan = prep()
        prompts = load_jsonl(WORK / "inputs" / "prompts.jsonl")
        n_zh_val = sum(p["lang"] == "zh" and p["kind"] == "harmless" for p in prompts)
        assert len(prompts) == len(LANGS) * 572 + (len(LANGS) - 1) * N_HARMLESS + n_zh_val, len(prompts)
        for run in RUNS:
            if (WORK / "STOP").exists():
                status(event="STOP file: halting before " + run)
                sys.exit(0)
            answer_run(plan, run, prompts)
        judge_all(plan, prompts)
        status(stage="done", event="ALL DONE")
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        status(stage="failed", event=f"FAILED: {type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
        raise
