"""проверка сохранённых ответов и повторная генерация на ID и OOD"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmark.evaluate import generate_predictions, read_jsonl, score_records
from benchmark.split_guard import canonical_key, partition
from calculator import RESULTS, ROOT, load_config, sha256


QWEN = ("shared_31m", "compact", "staged", "shared")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def check_files():
    for line in (RESULTS / "weights.sha256").read_text().splitlines():
        expected, filename = line.split()
        actual = sha256(ROOT / "checkpoint" / filename)
        if actual != expected:
            raise ValueError(f"{filename}: не совпал SHA-256, проверьте загрузку Git LFS")

    audit = load(RESULTS / "audit.json")
    assert audit["unique_expressions"] == 6_405_000
    for part in ("train", "validation"):
        assert audit[part]["wrong_partition"] == audit[part]["duplicates"] == 0
    return audit["train"]["sha256"] | audit["validation"]["sha256"]


def datasets(validation_hash):
    folder = RESULTS / "diagnostics"
    with gzip.open(folder / "validation.jsonl.gz") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == validation_hash
    public = read_jsonl(ROOT / "benchmark/data/public.jsonl")
    validation = read_gz(folder / "validation.jsonl.gz")
    ordinary = read_gz(folder / "diagnostic_id.jsonl.gz")
    long = read_gz(folder / "diagnostic_ood.jsonl.gz")
    limits = load(ROOT / "benchmark/spec.json")["operations"]
    seen = set()
    for rows, size in [(public, 25), (validation, 250), (ordinary, 500), (long, 125)]:
        counts = Counter((row["operation"], row["structure"]) for row in rows)
        assert len(counts) == 20 and set(counts.values()) == {size}
        for row in rows:
            expr = row["expression"]
            key = canonical_key(expr)
            assert key not in seen and partition(expr) == ("benchmark" if rows is public else "validation")
            seen.add(key)
            limit = limits[row["operation"]]["max_chars"]
            if rows is long:
                assert limit < len(expr) <= 2 * limit
            else:
                assert len(expr) <= limit
    return public, ordinary, long


def verify():
    if not __debug__:
        raise RuntimeError("запустите без -O")
    hashes = check_files()
    public, ordinary, long = datasets(hashes["validation"])
    print(f"{'model':14} {'val':>8} {'public':>8} {'ID':>8} {'OOD':>8} {'70/30':>8}")
    for name in ("baseline", "curriculum", *QWEN):
        folder = RESULTS / name
        log = load(folder / "training.json")
        assert log["config"] == load_config(name), name
        assert log["data_sha256"]["validation"] == hashes["validation"]
        best = max(log["history"], key=lambda row: row["validation"]["correct"])
        assert best["epoch"] == log["best_epoch"]
        metrics, _ = score_records(public, read_jsonl(folder / "predictions.jsonl"))
        files = ["metrics.json", "metrics_cpu.json"] if name == "shared" else ["metrics.json"]
        for filename in files:
            path = folder / filename
            saved = load(path)
            assert all(saved[key] == value for key, value in metrics.items()), path
        values = [best["validation"]["exact_match"], metrics["overall"]["exact_match"]]
        if name in QWEN:
            assert log["data_sha256"] == hashes
            for split, rows in [("id", ordinary), ("ood", long)]:
                scores, _ = score_records(rows, read_gz(folder / f"{split}.jsonl.gz"))
                values.append(scores["overall"]["exact_match"])
            values.append(0.7 * values[2] + 0.3 * values[3])
        print(f"{name:14}" + "".join(f" {value:7.2%}" for value in values))


def run(args, split):
    rows = read_gz(RESULTS / "diagnostics" / f"diagnostic_{split}.jsonl.gz")
    predictions = []
    for op in ("mul", "div", "mixed", "add", "sub"):
        group = [row for row in rows if row["operation"] == op]
        group.sort(key=lambda row: row["n_chars"])
        answers, _ = generate_predictions(group, args.model, args.device, args.batch_size)
        predictions.extend(answers)
        print(split, op, len(answers), flush=True)

    metrics, scored = score_records(rows, predictions)
    folder = args.output / split
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for answer in scored:
            print(json.dumps(answer), file=file)
    return metrics["overall"]["exact_match"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="путь к модели для повторной генерации на ID и OOD")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/diagnostics")
    args = parser.parse_args()
    if args.model:
        ordinary = run(args, "id")
        long = run(args, "ood")
        print(f"ID {ordinary:.2%}, OOD {long:.2%}, 70/30 {0.7 * ordinary + 0.3 * long:.2%}")
    else:
        verify()
