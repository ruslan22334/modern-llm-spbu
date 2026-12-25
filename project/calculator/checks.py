"""проверка арифметики, ограничений и разбиения данных"""
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from benchmark.split_guard import canonical_key, partition
from . import MAX_VALUE, SPEC, STRUCTURES


def calculate(node):
    if isinstance(node, ast.Constant):
        value = node.value
    else:
        a = calculate(node.left)
        b = calculate(node.right)
        if isinstance(node.op, ast.Add):
            value = a + b
        elif isinstance(node.op, ast.Sub):
            value = a - b
        elif isinstance(node.op, ast.Mult):
            value = a * b
        else:
            assert isinstance(node.op, ast.Div) and b != 0 and a % b == 0
            value = a // b
    assert abs(value) <= MAX_VALUE
    return value


def check_row(row, split, seen, *, count_tokens=len):
    expr = row["expression"]
    key = canonical_key(expr)
    assert key not in seen and partition(expr) == split
    seen.add(key)

    limits = SPEC["operations"][row["operation"]]
    signs = set(expr) & set("+-*/")
    assert signs <= set(limits["symbols"])
    assert row["operation"] != "mixed" or len(signs) >= 2
    assert row["n_chars"] == len(expr) <= limits["max_chars"]
    assert len(re.findall(r"[0-9]+", expr)) <= limits["max_operands"]
    depth = 0
    for symbol in expr:
        if symbol == "(":
            depth += 1
            assert depth <= SPEC["max_parenthesis_depth"]
        elif symbol == ")":
            depth -= 1

    assert row["prompt"] == expr + "="
    assert row["answer"] == str(calculate(ast.parse(expr, mode="eval").body))
    if "target" in row:
        assert split == "train"
        assert count_tokens(row["target"]) + 1 <= SPEC["generation"]["max_new_tokens"]
        *steps, answer = row["target"].split("=")
        assert answer == row["answer"]
        for step in steps:
            assert partition(step) == "train"
            assert str(calculate(ast.parse(step, mode="eval").body)) == answer


def check_batch(lines, split):
    keys = set()
    groups = Counter()
    tokens = steps = 0
    for line in lines:
        row = json.loads(line)
        check_row(row, split, keys)
        groups[row["operation"], row["structure"]] += 1
        if split == "train":
            target = row.get("target", row["answer"])
            tokens += len(row["prompt"]) + len(target) + 1
            steps += target.count("=")
    return keys, groups, tokens, steps


def check_file(path, split, seen, pool, workers):
    digest = hashlib.sha256()
    groups = Counter()
    tokens = steps = 0
    with path.open("rb") as src:
        while batches := list(islice(src, workers * 4000)):
            digest.update(b"".join(batches))
            jobs = [pool.submit(check_batch, batches[i:i + 4000], split)
                    for i in range(0, len(batches), 4000)]
            for job in jobs:
                keys, counts, length, n_steps = job.result()
                if not seen.isdisjoint(keys):
                    raise ValueError(f"повтор выражения в {path}")
                seen.update(keys)
                groups.update(counts)
                tokens += length
                steps += n_steps
            if groups.total() % 400000 < len(batches):
                print(path.parent.name, groups.total(), file=sys.stderr, flush=True)
    return groups, tokens, steps, digest.hexdigest()


def audit(folder, config, workers, *, baseline=False):
    if not __debug__:
        raise RuntimeError("для проверки нельзя отключать assert")
    seen = set()
    report = {}
    files = [("base", "train"), ("b", "extra"), ("c", "extra_2"), ("d", "extra_3")]
    if baseline:
        files = [("", "train")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("validation", "train"):
            counts = Counter()
            hashes = {}
            total_tokens = total_steps = 0
            for part, key in files if split == "train" else [("", "validation")]:
                path = folder / part / (split + ".jsonl")
                groups, tokens, steps, digest = check_file(path, split, seen, pool, workers)
                hashes[key] = digest
                counts.update(groups)
                total_tokens += tokens
                total_steps += steps
                print(part, split, groups.total(), digest, file=sys.stderr, flush=True)
            size = config["data"][split + "_per_group"]
            if counts != {(op, shape): size for op in SPEC["operations"] for shape in STRUCTURES}:
                raise ValueError(f"не совпали размеры групп {split}")
            report[split] = dict(examples=counts.total(), per_group=size, groups=len(counts),
                                 sha256=hashes, wrong_partition=0, duplicates=0)
            if split == "train":
                report[split].update(tokens_without_repeats=total_tokens,
                                     checked_intermediate_expressions=total_steps)
    report["unique_expressions"] = len(seen)
    return report
