"""промежуточные шаги для обучения, включая разложение произведений и деление"""
import ast
import re
from itertools import combinations

from benchmark.split_guard import partition
from . import LIMIT
from .checks import calculate


def render(node):
    return ast.unparse(node).replace(" ", "")


def printable(node):
    if isinstance(node, ast.Constant):
        if node.value >= 0:
            return node
        return ast.BinOp(left=ast.Constant(0), op=ast.Sub(), right=ast.Constant(-node.value))
    return ast.BinOp(left=printable(node.left), op=node.op, right=printable(node.right))


def choices(node, signed):
    if isinstance(node, ast.Constant):
        return
    a, b = node.left, node.right
    if isinstance(a, ast.Constant) and isinstance(b, ast.Constant):
        value = calculate(node)
        if value < 0 and (not signed or partition(f"0-{-value}") != "train"):
            return
        if partition(render(printable(node))) == "train":
            yield ast.Constant(value)
        return
    for left in choices(a, signed):
        yield ast.BinOp(left=left, op=node.op, right=b)
    for right in choices(b, signed):
        yield ast.BinOp(left=a, op=node.op, right=right)


def simple_target(expression, answer, signed=True):
    node = ast.parse(expression, mode="eval").body
    best = answer

    def search(tree, text, suffix):
        nonlocal best
        if isinstance(tree.left, ast.Constant) and isinstance(tree.right, ast.Constant):
            return
        for candidate in choices(tree, signed):
            step = render(printable(candidate))
            if partition(step) != "train":
                continue
            # 0-x может остаться на месте, пока вычисляем другую ветвь
            path = suffix if step == text else suffix + [step]
            target = answer
            for item in reversed(path):
                if len(item) + 1 + len(target) + 1 > LIMIT:
                    break
                target = item + "=" + target
            # при равном числе шагов оставляем более короткую запись
            if (target.count("="), -len(target)) > (best.count("="), -len(best)):
                best = target
            search(candidate, step, path)

    search(node, render(node), [])
    return best


def text(node):
    return render(printable(node))


def split_dividend(a, b):
    # делим на части, кратные b, начиная со старшего разряда частного
    if b <= 1 or a <= 0 or a % b:
        return
    scale = 10 ** (len(str(a // b)) - 1)
    previous = 0
    while scale >= 10:
        low = a % (scale * b)
        high = a - low
        scale //= 10
        if low and low != previous:
            previous = low
            yield (f"{high}/{b}+{low}/{b}", f"{high//b}+{low//b}")


def split_product(a, b):
    # разбиваем меньший множитель и оставляем промежуточную сумму на месте произведения
    a, b = max(a, b), min(a, b)
    if b < 10:
        return
    terms = [a * int(digit) * 10**i for i, digit in enumerate(reversed(str(b))) if digit != "0"]
    if 2 <= len(terms) <= 6:
        yield ("+".join(map(str, reversed(terms))),)


def ready(node):
    # у этих операций нет общих операндов, даже если числа в них совпадают
    if isinstance(node, ast.Constant):
        return
    if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
        value = calculate(node)
        if partition(text(node)) == "train" and (value >= 0 or partition(f"0-{-value}") == "train"):
            yield node
    else:
        yield from ready(node.left)
        yield from ready(node.right)


def replace(tree, changes):
    if tree in changes:
        return changes[tree]
    if isinstance(tree, ast.Constant):
        return tree
    return ast.BinOp(left=replace(tree.left, changes), op=tree.op, right=replace(tree.right, changes))


def expansions(tree, node):
    a, b = node.left.value, node.right.value
    if isinstance(node.op, ast.Div):
        kind, variants = "division", split_dividend(a, b)
    elif isinstance(node.op, ast.Mult):
        kind, variants = "products", split_product(a, b)
    else:
        return
    for parts in variants:
        if sum(map(len, parts)) >= LIMIT:
            continue
        if any(partition(part) != "train" for part in parts):
            continue
        if kind == "division" and any(partition(term) != "train" for term in parts[0].split("+")):
            continue
        steps = []
        for part in parts:
            branch = ast.parse(part, mode="eval").body
            steps.append(text(replace(tree, {node: branch})))
        if all(partition(step) == "train" for step in steps):
            yield tuple(steps), kind


def make_trace(expression, answer):
    root = ast.parse(expression, mode="eval").body
    if partition(expression) != "train" or str(calculate(root)) != answer:
        raise ValueError("ожидалась обучающая задача с верным ответом")
    best = None
    budget = LIMIT - len(answer) - 1

    def search(tree, steps, used, done, remaining):
        nonlocal best
        # предпочитаем полное решение, затем экономию на независимых шагах
        score = (done, used.count("parallel"), len(used), remaining)
        if best is None or score > best[0]:
            best = score, steps, used
        if isinstance(tree, ast.Constant):
            return
        nodes = list(ready(tree))
        width = len(nodes)
        for size in range(width, 0, -1):
            for group in combinations(nodes, size):
                changes = {n: ast.Constant(calculate(n)) for n in group}
                if size > 1 and any(text(n) == text(v) for n, v in changes.items()):
                    continue
                result = replace(tree, changes)
                tail = ()
                if isinstance(result, ast.BinOp):
                    step = text(result)
                    if partition(step) != "train":
                        continue
                    if step != text(tree):
                        tail = (step,)
                options = [((), ("parallel",) if size > 1 else ())]
                if size == 1:
                    options.extend((extra, (kind,)) for extra, kind in expansions(tree, group[0]))
                for extra, tags in options:
                    addition = extra + tail
                    cost = sum(len(s) + 1 for s in addition)
                    if cost <= remaining:
                        search(result, steps + addition, used + tags, done + size, remaining - cost)

    search(root, (), (), 0, budget)
    if not best[2]:
        return simple_target(expression, answer)
    target = "=".join((*best[1], answer))
    if len(target) + 1 > LIMIT or any(str(calculate(ast.parse(s, mode="eval").body)) != answer
                                     for s in best[1]):
        raise ValueError(f"неверная цепочка для {expression}: {target}")
    return target


def fits(steps, answer):
    return sum(len(step) + 1 for step in [*steps, answer]) <= LIMIT


def partial_sums(a, b):
    # если сумма по цифрам слишком длинная, объединяем соседние разряды
    a, b = max(a, b), min(a, b)
    for width in range(1, len(str(b))):
        base = 10 ** width
        terms = []
        rest, scale = b, 1
        while rest:
            rest, block = divmod(rest, base)
            if block:
                terms.append(str(a * block * scale))
            scale *= base
        if 2 <= len(terms) <= 6:
            yield "+".join(reversed(terms))


def reduce_product(numbers):
    # начинаем с коротких множителей, оставшиеся числа сохраняют свой порядок
    pairs = combinations(range(len(numbers)), 2)
    for i, j in sorted(pairs, key=lambda p: sum(len(str(numbers[k])) for k in p)):
        a, b = numbers[i], numbers[j]
        smaller = numbers.copy()
        smaller[i] = a * b
        smaller.pop(j)
        step = "*".join(map(str, smaller))
        if partition(f"{a}*{b}") == partition(step) == "train":
            return smaller, step
    return None


def product_target(row):
    answer = row["answer"]
    if answer == "0":
        return answer
    numbers = list(map(int, re.findall(r"[0-9]+", row["expression"])))
    steps = []
    while len(numbers) > 2:
        reduction = reduce_product(numbers)
        if reduction is None:
            return row["target"]
        numbers, step = reduction
        steps.append(step)

    # оставляем место для последнего произведения и самого ответа
    while steps and not fits(steps, answer):
        steps.pop(0)
    for step in partial_sums(*numbers):
        if fits(steps + [step], answer) and partition(step) == "train":
            return "=".join([*steps, step, answer])
    if "+" in row["target"]:
        return row["target"]
    return "=".join([*steps, answer])


def quotient_target(row):
    # сначала убираем разложение делимого на две части
    *old, answer = row["target"].split("=")
    steps = [s for s in old if "+" not in s]
    last = steps[-1] if steps else row["expression"]
    if re.fullmatch(r"[0-9]+/[0-9]+", last):
        a, b = map(int, last.split("/"))
        q = int(answer)
        scale = 10 ** (len(answer) - 1)
        high = q // scale * scale
        if b > 1 and high and high < q:
            # 234/13 = 10+(234-130)/13 = 10+8 = 18
            diff = f"{a}-{high*b}"
            first = f"{high}+({diff})/{b}"
            second = f"{high}+{q-high}"
            if fits(steps + [first], answer) and partition(first) == partition(diff) == "train":
                steps.append(first)
                if fits(steps + [second], answer) and partition(second) == "train":
                    steps.append(second)
    return "=".join([*steps, answer])


def make_target(row):
    row = dict(row, target=make_trace(row["expression"], row["answer"]))
    if row["operation"] == "mul":
        return product_target(row)
    if row["operation"] == "div":
        return quotient_target(row)
    return row["target"]
