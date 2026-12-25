"""Keep generated training expressions outside the benchmark hash partition.

The partition depends only on the expression and this public algorithm. It does
not reveal which expressions the teacher selected for the closed benchmark.
No expression is evaluated by this module.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any


_EXPRESSION = re.compile(r"[0-9+*/()\-]+", flags=re.ASCII)
_INTEGER = re.compile(r"0|[1-9][0-9]*", flags=re.ASCII)
_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def compact_json(value: Any) -> str:
    """Stable serialization used by both canonicalization and SHA-256."""
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def canonicalize(node: list | tuple) -> list:
    """Normalize an arithmetic tree without computing its numeric value.

    Leaves are ``['n', str(unsigned_integer)]``. Internal nodes are
    ``[operator, left, right]``; normalized ``+`` and ``*`` nodes may have more
    children. Addition and multiplication are flattened and sorted, while
    subtraction and division preserve their order and grouping.
    """
    if not isinstance(node, (list, tuple)) or not node:
        raise ValueError("An arithmetic node must be a nonempty list or tuple")
    operator = node[0]
    if operator == "n":
        if len(node) != 2 or not isinstance(node[1], str) or not _INTEGER.fullmatch(node[1]):
            raise ValueError("A literal must be an unsigned integer without leading zeros")
        return ["n", node[1]]
    if operator not in ("+", "-", "*", "/") or len(node) < 3:
        raise ValueError("Unsupported arithmetic node")
    if operator in ("-", "/") and len(node) != 3:
        raise ValueError("Subtraction and division must have two operands")
    children = [canonicalize(child) for child in node[1:]]
    if operator in ("+", "*"):
        flattened = []
        for child in children:
            if child[0] == operator:
                flattened.extend(child[1:])
            else:
                flattened.append(child)
        children = sorted(flattened, key=compact_json)
    return [operator, *children]


def _from_ast(node: ast.AST) -> list:
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0:
        return ["n", str(node.value)]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return [_OPERATORS[type(node.op)], _from_ast(node.left), _from_ast(node.right)]
    raise ValueError("Only unsigned integer literals and binary + - * / are allowed")


def canonical_key(expression: str) -> str:
    """Return the stable expression key; an optional final ``=`` is accepted.

    Parentheses and commutative/associative variants of ``+`` and ``*`` share
    a key. This is not a complete test for algebraic equivalence. The parser
    checks syntax, not exact division, benchmark limits, or numeric magnitude.
    """
    if not isinstance(expression, str):
        raise ValueError("Expression must be a string")
    source = expression[:-1] if expression.endswith("=") else expression
    if not _EXPRESSION.fullmatch(source):
        raise ValueError("Expected an ASCII expression without spaces")
    if any(not _INTEGER.fullmatch(match.group()) for match in re.finditer(r"[0-9]+", source)):
        raise ValueError("Leading zeros in integer literals are forbidden")
    try:
        tree = ast.parse(source, mode="eval")
        normalized = canonicalize(_from_ast(tree.body))
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Invalid or excessively nested arithmetic expression") from error
    return compact_json(normalized)


def bucket(expression: str) -> int:
    """Return ``int(SHA256(UTF8(canonical_key)), 16) % 100``."""
    digest = hashlib.sha256(canonical_key(expression).encode("utf-8")).hexdigest()
    return int(digest, 16) % 100


def partition(expression: str) -> str:
    """Return ``train`` (0..79), ``validation`` (80..89), or ``benchmark``.

    Use only ``train`` expressions for weight updates and ``validation`` for
    checkpoint selection. Reserve all buckets 90..99 for benchmark evaluation.
    """
    value = bucket(expression)
    if value < 80:
        return "train"
    if value < 90:
        return "validation"
    return "benchmark"
