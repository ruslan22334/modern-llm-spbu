"""подготовка задач для экспериментов с Llama и Qwen3"""
import argparse
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from benchmark.evaluate import read_jsonl
from benchmark.split_guard import canonical_key
from calculator import DATA, PARTS, RESULTS, SPEC, STRUCTURES, load_config
from calculator import expressions, samples
from calculator.checks import audit
from calculator.solutions import make_target


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    tmp.replace(path)


def baseline():
    cfg = load_config("baseline")
    rows = samples.generate(cfg["seed"], **cfg["data"])
    for split, examples in rows.items():
        save(DATA / f"{split}.jsonl", examples)


def diagnostics():
    rows = read_jsonl(DATA / "validation.jsonl")
    seen = {canonical_key(row["expression"]) for row in rows}
    for name, seed, size, draw in [("id", 2101, 500, samples.make_example),
                                   ("ood", 2102, 125, samples.long_example)]:
        tasks = samples.sample(seed, size, draw, seen)
        save(DATA / f"diagnostic_{name}.jsonl", tasks)
        print(name, len(tasks), flush=True)


def training_rows(part, seed, initial, size, seen):
    # в первой части сначала идут 200 тысяч перемешанных задач
    offset = 0
    if part == "base":
        rows = expressions.generate(seed, initial)
        for i, row in enumerate(rows):
            seen.add(canonical_key(row["expression"]))
            row["id"] = f"train-v2-{i}"
            yield row
        offset = len(rows)
        size -= initial

    # порядок и нумерация сохранены от последовательных удвоений выборки
    rng = random.Random(seed)
    prefix = {"base": "train", "b": "extra", "c": "extra", "d": "extra64"}[part]
    if part == "c":
        offset = size * len(SPEC["operations"]) * len(STRUCTURES) // 2
    for op in SPEC["operations"]:
        for structure in STRUCTURES:
            for row in expressions.make_group(rng, op, structure, size, seen):
                row["id"] = f"{prefix}-{offset}"
                offset += 1
                yield row


def annotate(batch):
    for row in batch:
        row["target"] = make_target(row)
    return batch


def solutions(rows, pool):
    # обрабатываем небольшими блоками, сохраняя исходный порядок примеров
    while block := list(islice(rows, 8000)):
        batches = [block[i:i+1000] for i in range(0, len(block), 1000)]
        for batch in pool.map(annotate, batches):
            yield from batch


def shared(workers):
    config = load_config("shared")
    initial = load_config("baseline")["data"]["train_per_group"]
    base_size = config["data"]["train_per_group"] // 8
    seen = set()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, (part, multiple) in enumerate(zip(PARTS, (1, 1, 2, 4), strict=True)):
            rows = training_rows(part, config["seed"] + i, initial, base_size * multiple, seen)
            save(DATA / part / "train.jsonl", solutions(rows, pool))
            print(part, len(seen), flush=True)


def check(name, workers):
    report = audit(DATA, load_config(name), workers, baseline=name == "baseline")
    expected = json.loads((RESULTS / name / "training.json").read_text(encoding="utf-8"))
    actual = report["train"]["sha256"] | report["validation"]["sha256"]
    if actual != expected["data_sha256"]:
        raise ValueError(f"выборка отличается от использованной в эксперименте: {actual}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["baseline", "shared", "diagnostics"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check-only", action="store_true", help="проверить уже созданную выборку")
    args = parser.parse_args()
    if args.check_only and args.dataset == "diagnostics":
        parser.error("--check-only относится к обучающим выборкам")
    if not args.check_only:
        if args.dataset == "baseline" or not (DATA / "validation.jsonl").exists():
            baseline()
        if args.dataset == "diagnostics":
            diagnostics()
        if args.dataset == "shared":
            shared(args.workers)
    if args.dataset != "diagnostics":
        check(args.dataset, args.workers)
