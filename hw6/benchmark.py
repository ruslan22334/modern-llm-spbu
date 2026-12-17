import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
import triton
from datasets import load_dataset
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

from decode import generate, greedy, speculative
from linear import prepare_target

ROOT = Path(__file__).resolve().parent


def load_models(cfg, dtype):
    tokenizer = AutoTokenizer.from_pretrained(cfg["target"], revision=cfg["target_revision"])
    other = AutoTokenizer.from_pretrained(cfg["draft"], revision=cfg["draft_revision"])
    if tokenizer.get_vocab() != other.get_vocab():
        raise ValueError("the two models must use the same token IDs")

    def load(name, device, precision):
        return AutoModelForCausalLM.from_pretrained(
            cfg[name], revision=cfg[name + "_revision"], torch_dtype=precision,
            device_map={"": device}, attn_implementation="sdpa", use_safetensors=True,
        ).eval()

    target = prepare_target(load("target", "cpu", "auto"))
    draft = load("draft", 0, dtype)
    eos = target.generation_config.eos_token_id
    return tokenizer, target, draft, [eos] if isinstance(eos, int) else eos


def prompts(cfg, tokenizer, split):
    if "gsm8k_dir" in cfg:
        path = Path(cfg["gsm8k_dir"]) / f"{split}.jsonl"
        dataset = [json.loads(line) for line in path.read_bytes().splitlines()]
    else:
        dataset = load_dataset(cfg["dataset"], cfg["subset"], split=split,
                               revision=cfg["dataset_revision"])
    indices = random.Random(cfg["seed"]).sample(range(len(dataset)), cfg[split])
    for i in indices:
        text = dataset[i]["question"] + "\n" + cfg["instruction"]
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], enable_thinking=False,
            add_generation_prompt=True, tokenize=True, return_tensors="pt",
        )
        yield i, ids.cuda()


def measure(method, target, draft, prompt, eos, limit):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if method == "generate":
        result = generate(target, prompt, eos, limit)
    elif method == "greedy":
        result = greedy(target, prompt, eos, limit)
    else:
        result = speculative(target, draft, prompt, eos, limit, int(method))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(**asdict(result), seconds=seconds, peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def summarize(rows, methods):
    baseline_time = sum(row["greedy"]["seconds"] for row in rows)
    summary = {}
    for method in methods:
        runs = [row[method] for row in rows]
        seconds = sum(run["seconds"] for run in runs)
        tokens = sum(len(run["ids"]) for run in runs)
        proposed = sum(run["proposed"] for run in runs)
        accepted = sum(run["accepted"] for run in runs)
        matches = sum(row[method]["ids"] == row["greedy"]["ids"] for row in rows)
        summary[method] = dict(
            seconds=seconds, tokens=tokens, tokens_s=tokens / seconds, speedup=baseline_time / seconds,
            acceptance=accepted / proposed if proposed else None, accepted=accepted, proposed=proposed,
            target_calls=sum(run["target_calls"] for run in runs),
            peak_mib=max(run["peak_mib"] for run in runs), matches=matches, total=len(rows),
        )
    return summary


def report(rows, methods):
    total = summarize(rows, methods)
    print("method      tok/s  speedup  accepted  calls  peak MiB   exact")
    for name, s in total.items():
        rate = "-" if s["acceptance"] is None else f'{s["acceptance"]:.1%}'
        print(f'{name:9} {s["tokens_s"]:7.2f} {s["speedup"]:7.2f}x {rate:>8} '
              f'{s["target_calls"]:6} {s["peak_mib"]:9.0f}   {s["matches"]}/{s["total"]}')
    repeats = sorted({row["repeat"] for row in rows})
    by_repeat = [summarize([r for r in rows if r["repeat"] == j], methods) for j in repeats]
    return {"overall": total, "by_repeat": by_repeat}


def select_k(summary, choices):
    scores = summary["overall"]
    if scores["generate"]["matches"] != scores["generate"]["total"]:
        raise RuntimeError("greedy differs from target.generate(), inspect train results")
    valid = [k for k in choices if scores[str(k)]["matches"] == scores[str(k)]["total"]]
    if not valid:
        raise RuntimeError("no K matched all greedy sequences on train")
    return max(valid, key=lambda k: scores[str(k)]["speedup"])


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def measure_question(cfg, models, methods, idx, prompt):
    _, target, draft, eos = models
    records = []
    seed = cfg["seed"] + idx * cfg["repeats"]
    for j in range(cfg["repeats"]):
        order = methods.copy()
        random.Random(seed + j).shuffle(order)
        row = {"index": idx, "repeat": j + 1}
        for method in order:
            row[method] = measure(method, target, draft, prompt, eos, cfg["max_new_tokens"])
        records.append(row)
    return records


def load_question(path, idx, repeats, methods):
    records = json.loads(path.read_text())
    if len(records) != repeats:
        raise ValueError(f"incomplete measurements: {path}")
    expected = {"index", "repeat", *methods}
    for j, row in enumerate(records, 1):
        if row.keys() != expected or row["index"] != idx or row["repeat"] != j:
            raise ValueError(f"incompatible measurements: {path}")
    return records


def run_split(cfg, models, split, choices, out):
    tokenizer = models[0]
    methods = ["generate", "greedy"] + [str(k) for k in choices]
    folder = out / split
    folder.mkdir(exist_ok=True)
    rows = []
    started = time.perf_counter()
    measured = 0
    total = cfg[split]
    for pos, (idx, prompt) in enumerate(prompts(cfg, tokenizer, split), 1):
        path = folder / f"{idx}.json"
        if path.exists():
            records = load_question(path, idx, cfg["repeats"], methods)
        else:
            records = measure_question(cfg, models, methods, idx, prompt)
            save(path, records)
            measured += 1
        rows.extend(records)

        errors = [m for m in methods if any(r[m]["ids"] != r["greedy"]["ids"] for r in records)]
        if errors or pos in (1, total) or pos % 5 == 0:
            minutes = (time.perf_counter() - started) / 60
            eta = f", ~{(total - pos) * minutes / measured:.1f} min left" if measured else ""
            status = f"mismatch at id={idx}: {errors}" if errors else "ok"
            print(f"{split} {pos}/{total} {status}{eta}", flush=True)
    summary = report(rows, methods)
    save(out / f"{split}.json", summary)
    return summary


def save_run_info(out, cfg, gsm8k_dir):
    # при продолжении нельзя смешивать замеры из разных запусков
    info = {
        "config": cfg,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "float16",
        "target_weights": "int8 projections, fp16 embedding and head",
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "code": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                 for f in ("decode.py", "benchmark.py", "linear.py")},
    }
    if gsm8k_dir:
        info["data_sha256"] = {s: hashlib.sha256((gsm8k_dir / f"{s}.jsonl").read_bytes()).hexdigest()
                               for s in ("train", "test")}
    meta = out / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("different environment or configuration, choose a new --out")
    save(meta, info)
    print(info["gpu"], "results:", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--gsm8k-dir", type=Path, help="directory with train.jsonl and test.jsonl")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    cfg = json.loads((ROOT / "config.json").read_text())
    if args.smoke:
        cfg.update(train=2, repeats=1, max_new_tokens=32)
    out = args.out / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    save_run_info(out, cfg, args.gsm8k_dir)
    if args.gsm8k_dir:
        cfg["gsm8k_dir"] = args.gsm8k_dir

    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    models = load_models(cfg, torch.float16)
    tokenizer, target, draft, eos = models
    _, warmup = next(prompts(cfg, tokenizer, "train"))
    for name in ["generate", "greedy", *map(str, cfg["k"])]:
        measure(name, target, draft, warmup, eos, 12)
    train = run_split(cfg, models, "train", cfg["k"], out)
    if args.smoke:
        return
    best = select_k(train, cfg["k"])
    print(f"selected K={best}", flush=True)
    test = run_split(cfg, models, "test", [best], out)
    save(out / "summary.json", dict(best_k=best, train=train, test=test))
    if any(v["matches"] != v["total"] for v in test["overall"].values()):
        raise RuntimeError("token IDs differ on test, inspect saved sequences")


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        main()
