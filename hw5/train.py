import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import Transformer

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
DATA = ROOT / "data"


def optimizers(model, cfg):
    args = dict(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    matrices, other = [], []
    for name, p in model.named_parameters():
        if cfg["optimizer"] == "muon" and name.startswith("blocks.") and p.ndim == 2:
            matrices.append(p)
        else:
            other.append(p)
    opts = [torch.optim.AdamW(other, betas=tuple(cfg["betas"]), fused=True, **args)]
    if matrices:
        opts.append(torch.optim.Muon(matrices, adjust_lr_fn="match_rms_adamw", **args))
    return opts


def learning_rate(step, steps, cfg):
    if step <= cfg["warmup"]:
        return cfg["lr"] * step / cfg["warmup"]
    progress = (step - cfg["warmup"]) / (steps - cfg["warmup"])
    floor = cfg["min_lr_ratio"]
    return cfg["lr"] * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)


def read_tokens(split, n):
    ids = np.fromfile(DATA / f"{split}.bin", dtype="<u2", count=n + 1)
    if len(ids) != n + 1:
        raise ValueError(f"{split}: need {n + 1} tokens, got {len(ids)}")
    return ids


def digest(ids):
    return hashlib.sha256(ids.tobytes()).hexdigest()


def loss_on(model, ids, context, stats=None):
    seq = torch.as_tensor(ids.astype(np.int32), device="cuda").long()
    x = seq[:-1].view(-1, context)
    y = seq[1:].view(-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return F.cross_entropy(model(x, stats).flatten(0, 1), y)


@torch.inference_mode()
def evaluate(model, ids, cfg):
    model.eval()
    size = cfg["micro_batch"] * cfg["context"]
    total = torch.zeros((), device="cuda")
    full = (len(ids) - 1) // cfg["context"] * cfg["context"]
    for i in range(0, full, size):
        batch = ids[i:min(i + size, full) + 1]
        total += loss_on(model, batch, cfg["context"]) * (len(batch) - 1)
    tail = len(ids) - 1 - full
    if tail:
        total += loss_on(model, ids[full:], tail) * tail
    loss = total.item() / (len(ids) - 1)
    return {"loss": loss, "perplexity": math.exp(loss)}


@torch.no_grad()
def relative_update(model, before):
    delta = torch.stack([(p - w).norm() for p, w in zip(model.parameters(), before)]).norm()
    return delta / torch.stack([w.norm() for w in before]).norm()


class TrainingLog:
    def __init__(self, path, batch, history):
        self.path = path
        self.batch = batch
        self.history = history
        torch.cuda.reset_peak_memory_stats()
        self.loss_sum = torch.zeros((), device="cuda")
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    @torch.no_grad()
    def record(self, step, lr, grad, relative, stats):
        rms = {k.replace("_ms", "_rms"): torch.stack(v).mean().sqrt().item()
               for k, v in stats.items()}
        torch.cuda.synchronize()
        duration = time.perf_counter() - self.started
        prev = self.history[-1] if self.history else {}
        interval_steps = step - prev.get("step", 0)
        peak = max(prev.get("peak_mib", 0), torch.cuda.max_memory_allocated() / 2**20)
        row = dict(step=step, tokens=step * self.batch, seconds=prev.get("seconds", 0) + duration,
                   loss=self.loss_sum.item() / interval_steps, lr=lr, grad_norm=grad.item(),
                   relative_update=relative.item(), **rms, tokens_s=interval_steps * self.batch / duration,
                   peak_mib=peak)
        self.history.append(row)
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.history))
        print(f'{step}: loss={row["loss"]:.4f}, {row["tokens_s"]:.0f} tok/s, {peak:.0f} MiB', flush=True)

    def start_interval(self):
        self.loss_sum.zero_()
        self.started = time.perf_counter()


def run(name, smoke, until):
    cfg = {**CONFIG["model"], **CONFIG["training"], **CONFIG["experiments"][name]}
    batch = cfg["context"] * cfg["global_batch"]
    micro = cfg["context"] * cfg["micro_batch"]
    budget = CONFIG["data"]["train_tokens"]
    assert batch % micro == 0 and budget % batch == 0
    steps = budget // batch
    end = 1 if smoke else (until or steps)
    if not 1 <= end <= steps:
        raise ValueError(f"expected 1 to {steps} steps")
    out = ROOT / ("smoke" if smoke else "results") / name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "checkpoints" / f"{name}.pt"
    ckpt.parent.mkdir(exist_ok=True)

    ids = read_tokens("train", end * batch)
    if not smoke and end == steps:
        manifest = json.loads((DATA / "manifest.json").read_text())
        if manifest["source"] != CONFIG["data"] or digest(ids) != manifest["sha256"]["train"]:
            raise ValueError("unexpected training data")

    torch.manual_seed(CONFIG["seed"])
    model = Transformer(cfg).cuda()
    opts = optimizers(model, cfg)
    params = sum(p.numel() for p in model.parameters())
    history, start = [], 0
    if not smoke and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        history = state["history"]
        start = history[-1]["step"]
        if state["config"] != CONFIG or state["prefix"] != digest(ids[:start * batch + 1]):
            raise ValueError("config or training data changed since checkpoint")
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["optimizers"], strict=True):
            opt.load_state_dict(saved)
        del state
        if start == steps and (out / "metrics.json").is_file():
            saved = json.loads((out / "metrics.json").read_text())
            if saved["seconds"] == history[-1]["seconds"] and saved["config"] == cfg:
                print(name, "already finished")
                return
    if end < start:
        raise ValueError(f"already trained for {start} steps")
    print(f"{name}: {params:,} parameters, steps {start} -> {end} / {steps}", flush=True)

    log = TrainingLog(out / "train.jsonl", batch, history)
    for step in range(start + 1, end + 1):
        record = step in (1, end) or step % cfg["log_every"] == 0 or step % cfg["save_every"] == 0
        stats = {"logit_ms": [], "activation_ms": []} if record else None
        model.zero_grad(set_to_none=True)
        for j in range(0, batch, micro):
            i = (step - 1) * batch + j
            loss = loss_on(model, ids[i:i + micro + 1], cfg["context"], stats if j == 0 else None)
            loss = loss / (batch // micro)
            loss.backward()
            log.loss_sum += loss.detach()

        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        if record:
            before = [p.detach().clone() for p in model.parameters()]
        lr = learning_rate(step, steps, cfg)
        for opt in opts:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()

        if record:
            relative = relative_update(model, before)
            del before
            log.record(step, lr, grad, relative, stats)
            if not smoke and (step == end or step % cfg["save_every"] == 0):
                torch.save(dict(model=model.state_dict(), optimizers=[o.state_dict() for o in opts],
                                history=history, config=CONFIG, prefix=digest(ids[:step * batch + 1])),
                           ckpt.with_suffix(".tmp"))
                ckpt.with_suffix(".tmp").replace(ckpt)
            log.start_interval()

    if not smoke and end < steps:
        return
    elapsed = history[-1]["seconds"]
    result = dict(name=name, parameters=params, seed=CONFIG["seed"], config=cfg,
                  gpu=torch.cuda.get_device_name(), tokens=end * batch, seconds=elapsed,
                  tokens_s=end * batch / elapsed, peak_mib=history[-1]["peak_mib"], smoke=smoke)
    for split in (["validation"] if smoke else ["validation", "test"]):
        data = read_tokens(split, micro if smoke else CONFIG["data"]["eval_tokens"])
        if not smoke and digest(data) != manifest["sha256"][split]:
            raise ValueError(f"{split} data changed")
        result[split] = evaluate(model, data, cfg)
        print(split, result[split], flush=True)
    metrics_file = out / "metrics.json"
    metrics_file.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
    metrics_file.with_suffix(".tmp").replace(metrics_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["all", *CONFIG["experiments"]])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--until", type=int)
    args = parser.parse_args()
    names = CONFIG["experiments"] if args.experiment == "all" else [args.experiment]
    for name in names:
        run(name, args.smoke, args.until)
