"""исходная выборка для Llama, общая валидация и два набора для сравнения"""
import ast
import random

from benchmark.split_guard import canonical_key, partition
from . import MAX_VALUE, SPEC, STRUCTURES
from .checks import calculate
from .expressions import OPS


def make_pattern(rng, operation, structure):
    limits = SPEC["operations"][operation]
    minimum = 3 if operation == "mixed" else 2
    if structure == "simple":
        pattern = "?".join(["x"] * minimum)
    elif structure == "chain":
        count = rng.randint(minimum + 1, limits["max_operands"])
        pattern = "?".join(["x"] * count)
    elif structure == "grouped":
        pattern = rng.choice(["(x?x)?(x?x)", "(x?x)?x?x", "x?(x?x)?x", "x?x?(x?x)"])
    else:
        patterns = ["x?(x?(x?x))", "((x?x)?x)?x", "x?((x?x)?x)", "(x?(x?x))?x"]
        if limits["max_operands"] >= 6:
            patterns += ["x?(x?((x?x)?(x?x)))", "((x?x)?(x?x))?(x?x)", "x?((x?(x?x))?x)?x"]
        pattern = rng.choice(patterns)

    signs = rng.choices(limits["symbols"], k=pattern.count("?"))
    if operation == "mixed" and len(set(signs)) == 1:
        signs[0] = rng.choice([s for s in limits["symbols"] if s != signs[0]])
    return pattern.replace("?", "{}").format(*signs)


def fill(node, rng, max_digits, multiple=1):
    """подбирает числа так, чтобы значение поддерева делилось на multiple"""
    if isinstance(node, ast.Name):
        digits = rng.randint(1, max_digits)
        first = 0 if digits == 1 else 10 ** (digits - 1)
        value = rng.randint(first, 10**digits - 1) * multiple
        numbers = [value]
    else:
        # для суммы и разности кратны обе части, для произведения достаточно левой
        op = type(node.op)
        right_multiple = multiple if op in (ast.Add, ast.Sub) else 1
        right, right_numbers = fill(node.right, rng, max_digits, right_multiple)
        if op == ast.Div:
            # сначала вычисляем делитель, затем строим кратное ему делимое
            if right == 0:
                raise ZeroDivisionError
            multiple *= abs(right)
        left, left_numbers = fill(node.left, rng, max_digits, multiple)
        value = OPS[op](left, right)
        numbers = left_numbers + right_numbers

    if abs(value) > MAX_VALUE:
        raise OverflowError
    return value, numbers


def make_example(rng, operation, structure):
    pattern = make_pattern(rng, operation, structure)
    tree = ast.parse(pattern, mode="eval").body
    try:
        answer, numbers = fill(tree, rng, rng.choice([2, 4, 6, 8, 12]))
    except (ZeroDivisionError, OverflowError):
        return None

    expression = pattern.replace("x", "{}").format(*numbers)
    if len(expression) > SPEC["operations"][operation]["max_chars"]:
        return None
    return {
        "expression": expression,
        "prompt": expression + "=",
        "answer": str(answer),
        "operation": operation,
        "structure": structure,
        "n_chars": len(expression),
    }


def add_group(data, seen, rng, operation, structure, sizes):
    remaining = sizes.copy()
    for _ in range(100 * sum(sizes.values())):
        example = make_example(rng, operation, structure)
        if example is None:
            continue
        expression = example["expression"]
        split = partition(expression)
        if split == "benchmark" or not remaining[split]:
            continue

        # один набор ключей на все группы, так как (1+2)+3 и 3+2+1 совпадают
        key = canonical_key(expression)
        if key in seen:
            continue
        seen.add(key)
        example["id"] = f"{split}-{len(data[split])}"
        data[split].append(example)
        remaining[split] -= 1
        if not any(remaining.values()):
            return
    raise RuntimeError(f"не удалось набрать {operation}/{structure}, осталось {remaining}")


def generate(seed, train_per_group, validation_per_group):
    sizes = {"train": train_per_group, "validation": validation_per_group}
    if min(sizes.values()) < 1:
        raise ValueError("размеры групп должны быть положительными")
    rng = random.Random(seed)
    data = {"train": [], "validation": []}
    seen = set()
    for operation in SPEC["operations"]:
        for structure in STRUCTURES:
            add_group(data, seen, rng, operation, structure, sizes)

    for rows in data.values():
        rng.shuffle(rows)
    return data


def long_example(rng, op, structure):
    # увеличиваем только разрядность, сохраняя исходные формы выражений
    pattern = make_pattern(rng, op, structure)
    tree = ast.parse(pattern, mode="eval").body
    try:
        answer, numbers = fill(tree, rng, rng.choice([12, 16, 24, 32, 40]))
    except ArithmeticError:
        return None
    expression = pattern.replace("x", "{}").format(*numbers)
    limit = SPEC["operations"][op]["max_chars"]
    if limit < len(expression) <= limit * SPEC["ood_max_chars_multiplier"]:
        return dict(expression=expression, prompt=expression + "=", answer=str(answer),
                    operation=op, structure=structure, n_chars=len(expression))


def sample(seed, per_group, draw, seen):
    rng = random.Random(seed)
    rows = []
    for op in SPEC["operations"]:
        for structure in STRUCTURES:
            count = 0
            for _ in range(5000 * per_group):
                row = draw(rng, op, structure)
                if row is None or partition(row["expression"]) != "validation":
                    continue
                key = canonical_key(row["expression"])
                if key in seen:
                    continue
                seen.add(key)
                value = calculate(ast.parse(row["expression"], mode="eval").body)
                if str(value) != row["answer"]:
                    raise ValueError(row)
                row["id"] = f"diag-{seed}-{op}-{structure}-{count}"
                rows.append(row)
                count += 1
                if count == per_group:
                    break
            else:
                raise RuntimeError(f"не удалось собрать {op}/{structure}")
    rng.shuffle(rows)
    return rows
