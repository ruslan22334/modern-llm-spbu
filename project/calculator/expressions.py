"""генератор обучающих выражений для Qwen3"""
import ast
import math
import operator
import random
from functools import cache
from itertools import permutations, product

from benchmark.split_guard import canonical_key, partition
from . import MAX_VALUE, SPEC, STRUCTURES


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.floordiv,
}


@cache
def layouts(n, depth):
    """все расстановки скобок для n чисел без обёртки всего выражения"""
    if n == 1:
        return ("x",)

    def side(k):
        yield from layouts(k, depth)
        if k > 1 and depth > 0:
            for part in layouts(k, depth - 1):
                yield f"({part})"

    return tuple(sorted({left + "?" + right for k in range(1, n)
                         for left in side(k) for right in side(n - k)}))


def structure(layout, mixed):
    if "(" not in layout:
        return "simple" if layout.count("x") == (3 if mixed else 2) else "chain"
    depth = 0
    for symbol in layout:
        if symbol == "(":
            depth += 1
            if depth > 1:
                return "nested"
        elif symbol == ")":
            depth -= 1
    return "grouped"


def patterns_for(op, group):
    result = {}
    for n in range(3 if op == "mixed" else 2, SPEC["operations"][op]["max_operands"] + 1):
        choices = [s for s in layouts(n, SPEC["max_parenthesis_depth"])
                   if structure(s, op == "mixed") == group]
        if choices:
            result[n] = choices
    return result


def signs_for(rng, op, n):
    symbols = SPEC["operations"][op]["symbols"]
    if op != "mixed":
        return symbols * (n - 1)
    signs = rng.choices(symbols, k=n - 1)
    while len(set(signs)) == 1:
        signs = rng.choices(symbols, k=n - 1)
    return signs


def fill(node, rng, digits, modulus=1, remainder=0):
    """значение поддерева должно давать заданный остаток по модулю modulus"""
    if isinstance(node, ast.Name):
        size = rng.randint(1, digits)
        start = 0 if size == 1 else 10 ** (size - 1)
        value = rng.randint(start, 10**size - 1) * modulus + remainder
        numbers = [value]
    else:
        op = type(node.op)
        b, right = fill(node.right, rng, digits)
        if op == ast.Div:
            if b == 0:
                raise ZeroDivisionError
            # делимое кратно b, а частное имеет нужный остаток
            modulus *= abs(b)
            remainder = remainder * b % modulus
        elif op == ast.Add:
            remainder = (remainder - b) % modulus
        elif op == ast.Sub:
            remainder = (remainder + b) % modulus
        elif modulus > 1:
            # для произведения решаем a * b ≡ remainder (mod modulus)
            g = math.gcd(b, modulus)
            if remainder % g:
                raise ValueError("нет подходящего множителя")
            modulus //= g
            remainder = (remainder // g * pow(b // g, -1, modulus)) % modulus
        a, left = fill(node.left, rng, digits, modulus, remainder)
        value = OPS[op](a, b)
        numbers = left + right

    if abs(value) > MAX_VALUE:
        raise OverflowError
    return value, numbers


def digit_pair(rng, digits, carry):
    # один перенос в случайном разряде или ни одного
    position = rng.randrange(digits) if carry else None
    a = b = 0
    for k in range(digits):
        if k == position:
            x = rng.randint(1, 9)
            y = rng.randint(10 - x, 9)
        else:
            limit = 8 if k - 1 == position else 9
            minimum = 1 if k == digits - 1 else 0
            x = rng.randint(minimum, limit - minimum)
            y = rng.randint(minimum, limit - x)
        a += x * 10**k
        b += y * 10**k
    return a, b


def binary_examples(rng, op):
    sign = SPEC["operations"][op]["symbols"][0]
    calculate = OPS[{"add": ast.Add, "sub": ast.Sub, "mul": ast.Mult, "div": ast.Div}[op]]
    for a, b in product(range(100), repeat=2):
        if sign in "+*":
            if a > b:
                continue
            if rng.randrange(2):
                a, b = b, a
        if sign == "/" and (b == 0 or a % b):
            continue
        yield f"{a}{sign}{b}", calculate(a, b)

    for digits in range(3, 13):
        power = 10**digits
        if op == "add":
            yield f"1+{power-1}", power
        elif op == "sub":
            yield f"{power}-1", power-1

    if op in ("add", "sub"):
        for digits, carry in product(range(3, 8), (False, True)):
            for _ in range(80):
                a, b = digit_pair(rng, digits, carry)
                if op == "add":
                    yield f"{a}+{b}", a+b
                else:
                    yield f"{a+b}-{a}", b

    for _ in range(220):
        digits = rng.randint(3, 9)
        a = rng.randrange(10**(digits-1), 10**digits)
        b = rng.randint(1, 9)
        if op == "add":
            yield f"{a}+0", a
            yield f"{a}+{10**digits-a}", 10**digits
            yield f"{a}+{a}", a*2
        elif op == "sub":
            yield f"{a}-{a}", 0
            yield f"{a}-{a+b}", -b
            yield f"{a+b}-{a}", b
            yield f"{a}-0", a
        elif op == "mul":
            for m in (0, 1, 10, 100, 1000):
                yield rng.choice([f"{a}*{m}", f"{m}*{a}"]), a*m
        else:
            for d in (1, 10, 100, 1000):
                yield f"{a*d}/{d}", a
            yield f"{a}/{a}", 1
            yield f"0/{a}", 0


def mixed_examples(rng, group):
    for a, b, c in product(range(10), repeat=3):
        if group == "simple":
            yield rng.choice([f"{a}*{b}+{c}", f"{c}+{a}*{b}"]), a*b+c
            yield f"{a}*{b}-{c}", a*b-c
            yield f"{a}-{b}+{c}", a-b+c
            yield f"{a}+{b}-{c}", a+b-c
            if c == 0:
                yield f"{a}-{b}+10", a-b+10
        elif group == "grouped":
            yield rng.choice([f"({a}+{b})*{c}", f"{c}*({a}+{b})"]), (a+b)*c
            yield rng.choice([f"({a}-{b})*{c}", f"{c}*({a}-{b})"]), (a-b)*c
            if c > 1 and (a+b) % c == 0:
                yield f"({a}+{b})/{c}", (a+b)//c


def make_group(rng, op, group, size, seen):
    limits = SPEC["operations"][op]
    patterns = patterns_for(op, group)
    rows = []

    def add(expr, answer):
        if len(expr) > limits["max_chars"] or partition(expr) != "train":
            return False
        key = canonical_key(expr)
        if key in seen:
            return False
        seen.add(key)
        rows.append(dict(expression=expr, prompt=expr+"=", answer=str(answer),
                         operation=op, structure=group, n_chars=len(expr)))
        return True

    def draw(layout, signs):
        pattern = layout.replace("?", "{}").format(*signs)
        tree = ast.parse(pattern, mode="eval").body
        for _ in range(500):
            try:
                value, numbers = fill(tree, rng, rng.choice([2, 3, 4, 6, 8, 12]))
            except (ArithmeticError, ValueError):
                continue
            if add(pattern.replace("x", "{}").format(*numbers), value):
                return
        raise RuntimeError(f"не удалось заполнить шаблон {pattern}")

    if op != "mixed" and group == "simple":
        for expr, answer in binary_examples(rng, op):
            add(expr, answer)
    if op == "mixed" and group in ("simple", "grouped"):
        for expr, answer in mixed_examples(rng, group):
            add(expr, answer)

    # сначала покрываем все формы, включая 24 порядка четырёх разных знаков
    for n, choices in patterns.items():
        for layout in choices:
            if op == "mixed" and n == 5:
                for signs in permutations(limits["symbols"]):
                    draw(layout, signs)
            else:
                draw(layout, signs_for(rng, op, n))
    if len(rows) > size:
        raise ValueError(f"{op}/{group} требует минимум {len(rows)} примеров")

    while len(rows) < size:
        n = rng.choice(list(patterns))
        draw(rng.choice(patterns[n]), signs_for(rng, op, n))
    return rows


def generate(seed, train_per_group):
    rng = random.Random(seed)
    rows, seen = [], set()
    for op in SPEC["operations"]:
        for group in STRUCTURES:
            rows.extend(make_group(rng, op, group, train_per_group, seen))
        print(op, len(rows), flush=True)
    rng.shuffle(rows)
    return rows
