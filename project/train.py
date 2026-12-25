"""обучение на одной GPU и выбор весов по точности генерации"""
import argparse
import json
import math
import time

import torch
import transformers
from transformers import GenerationConfig

from benchmark.evaluate import MAX_NEW_TOKENS, decode_continuation, read_jsonl, score_records
from calculator import DATA, PARTS, ROOT, load_config, sha256
from calculator import baseline, batches
from calculator.model import build_model


VARIANTS = ("baseline", "curriculum", "shared", "shared_31m", "compact", "staged")


def learning_rate(step, total, cfg):
    warmup = cfg["warmup_steps"]
    if step <= warmup:
        return cfg["lr"] * step / warmup
    progress = (step - warmup) / (total - warmup)
    floor = cfg["min_lr_ratio"]
    return cfg["lr"] * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)


def prompts(rows, tokenizer, batch_size):
    # при обучении паддинг справа, при генерации слева
    batches = []
    for i in range(0, len(rows), batch_size):
        batch = tokenizer([r["prompt"] for r in rows[i:i + batch_size]], add_special_tokens=False,
                          padding=True, padding_side="left", return_tensors="pt")
        if batch.input_ids.shape[1] + MAX_NEW_TOKENS > tokenizer.model_max_length:
            raise ValueError("превышен размер контекста")
        if batch.input_ids.eq(tokenizer.unk_token_id).any():
            raise ValueError("неизвестный символ")
        batches.append((batch.input_ids, batch.attention_mask))
    return batches


@torch.inference_mode()
def predict(model, tokenizer, rows, batches):
    model.eval()
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                              bos_token_id=tokenizer.bos_token_id, return_dict_in_generate=False)
    predictions = []
    for ids, mask in batches:
        output = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                generation_config=config)
        for sequence in output.tolist():
            result = decode_continuation(sequence, ids.shape[1], tokenizer, {tokenizer.eos_token_id})
            predictions.append(dict(id=rows[len(predictions)]["id"], **result))
    return predictions


def validate(model, tokenizer, rows, batches):
    predictions = predict(model, tokenizer, rows, batches)
    metrics, scored = score_records(rows, predictions)
    with_steps = [r for r in scored if "=" in r["prediction"]]
    return dict(metrics["overall"], with_separator=len(with_steps),
                correct_with_separator=sum(r["correct"] for r in with_steps))


def load_data(config, tokenizer, info):
    cfg = config["training"]
    hashes = info["data_sha256"]
    if "number_format" not in config:
        path = DATA / "train.jsonl"
        hashes["train"] = sha256(path)
        rows = read_jsonl(path)
        return baseline.encode(rows, tokenizer), rows, []

    folders = [DATA / part for part in PARTS]
    data = None
    size = cfg["examples_per_epoch"]
    for folder, key in zip(folders, ("train", "extra", "extra_2", "extra_3"), strict=True):
        path = folder / "train.jsonl"
        hashes[key] = sha256(path)
        chunk = batches.encode_file(path, tokenizer, config["number_format"], size)
        data = chunk if data is None else batches.join_data(data, chunk, tokenizer.pad_token_id)
        del chunk
        size = len(data[2])
    if size != config["data"]["train_per_group"] * 20:
        raise ValueError("проверьте размер обучающей выборки")
    repeat = batches.longest_quarter(folders, config["seed"]) if cfg["repeat_longest_quarter"] else []
    info.update(unique_examples=size, examples_per_validation=cfg["examples_per_epoch"],
                repeated_examples_per_cycle=len(repeat))
    # длины и порядок батчей нужны на CPU, сами токены храним на GPU
    return tuple(t if i == 2 else t.cuda() for i, t in enumerate(data)), None, repeat


def make_batches(rows, lengths, repeat, variant, config, epoch):
    seed, cfg = config["seed"], config["training"]
    size = cfg["batch_size"]
    if rows is not None:
        sorted_epochs = cfg["curriculum_epochs"] if variant == "curriculum" else 0
        order = baseline.epoch_order(rows, seed, epoch, sorted_epochs)
        return torch.tensor(order).split(size), int(lengths.sum())
    order = batches.training_order(lengths, cfg["examples_per_epoch"], seed, epoch, repeat)
    return batches.plan(lengths, order, size, seed + epoch), int(lengths[order].sum())


def train_epoch(trainer, optimizer, data, groups, epoch, cfg):
    x, y, lengths, *aux = data
    device = next(trainer.parameters()).device
    stats = torch.zeros(4, device=device) if aux else None
    llama = not aux and trainer.config.model_type == "llama"
    if not llama:
        # округляем длину каждого батча до ближайшего большего кратного четырём
        widths = ((lengths[groups].amax(1) + 3) // 4 * 4).tolist()
        counts = y.ne(-100).sum(1).cpu()[groups].sum(1).tolist()
        groups = groups.to(device)

    trainer.train()
    total, count = 0, 0
    for i, ids in enumerate(groups):
        step = (epoch - 1) * len(groups) + i + 1
        optimizer.param_groups[0]["lr"] = learning_rate(step, cfg["epochs"] * len(groups), cfg)
        optimizer.zero_grad(set_to_none=True)
        width = int(lengths[ids].max()) if llama else widths[i]
        inputs = x[ids, :width].to(device=device, dtype=torch.long)
        labels = y[ids, :width].to(device=device, dtype=torch.long)
        n = int(labels.ne(-100).sum()) if llama else counts[i]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs.is_cuda):
            if aux:
                loss, values = trainer(inputs, labels, aux[0][ids, :width].long())
                stats.add_(values.detach())
            else:
                mask = inputs.ne(trainer.config.pad_token_id) if llama else None
                loss = trainer(input_ids=inputs, attention_mask=mask, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainer.parameters(), cfg["clip"], error_if_nonfinite=True)
        optimizer.step()
        total += (loss.item() if llama else loss.detach()) * n
        count += n
        if (i+1) % 100 == 0 or i+1 == len(groups):
            print(f"epoch {epoch}, step {i+1}/{len(groups)}, loss {float(total)/count:.5f}", flush=True)

    optimizer.zero_grad(set_to_none=True)
    metrics = {"train_loss": float(total) / count}
    if aux:
        digit, carry, labels_count, correct = stats.tolist()
        metrics.update(mean_batch_digit_loss=digit/len(groups), carry_loss=carry/labels_count,
                       carry_labels=int(labels_count), carry_accuracy=correct/labels_count)
    return metrics


def stop_reason(history, cfg):
    if len(history) >= cfg["epochs"]:
        return "epoch_limit"
    patience = cfg.get("patience", 0)
    if history and patience:
        # при равенстве сохраняем первую эпоху с лучшим результатом
        best = max(history, key=lambda row: row["validation"]["correct"])
        if history[-1]["epoch"] - best["epoch"] >= patience:
            return "early_stopping"
    return None


def write_metrics(folder, info, history):
    best = max(history, key=lambda row: row["validation"]["correct"])
    report = dict(**info, best_epoch=best["epoch"], history=history,
                  stop_reason=stop_reason(history, info["config"]["training"]))
    temp = folder / "metrics.tmp"
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp.replace(folder / "metrics.json")
    return report


def run(variant):
    config = load_config(variant)
    cfg = config["training"]
    dest = ROOT / "runs" / variant
    dest.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("для обучения нужна GPU с поддержкой BF16")
    torch.set_num_threads(2)
    if "number_format" in config:
        torch.cuda.set_per_process_memory_fraction(cfg.get("memory_fraction", .65))

    model, tok = build_model(config)
    trainer = model
    weight = config.get("number_format", {}).get("carry_weight", 0)
    if weight:
        from calculator.staged import CarryTrainer
        trainer = CarryTrainer(model, weight)
    trainer.cuda()
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                  weight_decay=cfg["weight_decay"], fused=True)
    validation = read_jsonl(DATA / "validation.jsonl")
    info = dict(variant=variant, config=config, parameters=model.num_parameters(),
                data_sha256={"validation": sha256(DATA / "validation.jsonl")},
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__)
    if weight:
        info["aux_parameters"] = sum(p.numel() for p in trainer.head.parameters())
    data, rows, repeat = load_data(config, tok, info)
    batch_size = cfg["validation_batch_size"]
    if rows is None:
        val_batches = prompts(validation, tok, batch_size)

    history = []
    checkpoint = dest / "last.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["info"] != info:
            raise ValueError("настройки или данные изменились с предыдущего запуска")
        trainer.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state

    while not stop_reason(history, cfg):
        epoch = len(history) + 1
        start = time.perf_counter()
        groups, tokens = make_batches(rows, data[2], repeat, variant, config, epoch)
        metrics = train_epoch(trainer, optimizer, data, groups, epoch, cfg)
        elapsed = time.perf_counter() - start
        if rows is None:
            scores = validate(model, tok, validation, val_batches)
        else:
            scores = baseline.validate(model, tok, validation, batch_size, dest)
        if not history or scores["correct"] > max(row["validation"]["correct"] for row in history):
            model.save_pretrained(dest / "best")
            tok.save_pretrained(dest / "best")
        previous = history[-1]["tokens"] if history else 0
        history.append(dict(epoch=epoch, **metrics, validation=scores, train_seconds=elapsed,
                            total_seconds=time.perf_counter()-start, tokens=previous+tokens,
                            examples=epoch * cfg.get("examples_per_epoch", len(data[2])),
                            peak_mib=torch.cuda.max_memory_allocated() / 2**20))
        tmp = dest / "last.tmp"
        torch.save(dict(info=info, model=trainer.state_dict(), optimizer=optimizer.state_dict(),
                        history=history), tmp)
        tmp.replace(checkpoint)
        report = write_metrics(dest, info, history)
        print(f"validation {scores['correct']}/{len(validation)}, best {report['best_epoch']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    run(parser.parse_args().variant)
