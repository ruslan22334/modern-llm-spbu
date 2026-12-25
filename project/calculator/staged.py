"""разложение последней пары множителей и предсказание переносов только для staged"""
import re

import torch
from torch import nn
from torch.nn import functional as F

from benchmark.split_guard import partition
from . import LIMIT
from .model import pieces


# в train у двух множителей вместе до 23 цифр, меньший содержит до 11
# в столбце до 11 произведений по 81, перенос не превосходит 98
CLASSES = 100


def product_carries(left, right, answer):
    a = [int(c) for c in left[::-1]]
    b = [int(c) for c in right[::-1]]
    columns = [0] * (len(a) + len(b))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            columns[i + j] += x * y

    carry = 0
    result = []
    for i, digit in enumerate(answer[::-1]):
        carry, remainder = divmod(columns[i] + carry, 10)
        if remainder != int(digit) or carry >= CLASSES:
            raise ValueError(f"неверный разряд {i} в {left}*{right}={answer}")
        result.append(carry)
    if carry or any(columns[len(result):]):
        raise ValueError("неполный ответ")
    return result


def blocks(number, width):
    # пропускаем нулевые блоки, но сохраняем сдвиги остальных
    result = []
    offset = 0
    while number:
        number, part = divmod(number, 10**width)
        if part:
            result.append((part, offset))
        offset += width
    return result[::-1]


def sum_carries(terms, answer):
    carry = 0
    result = []
    for i, digit in enumerate(answer[::-1]):
        total = carry + sum(int(t[-1-i]) for t in terms if i < len(t))
        carry, remainder = divmod(total, 10)
        if remainder != int(digit):
            raise ValueError("неверная сумма частичных произведений")
        result.append(carry)
    if carry or any(len(t) > len(answer) for t in terms):
        raise ValueError("пропущен старший разряд суммы")
    return result


def token_carries(number, digits):
    # после пары цифр нужен выходной перенос её старшего разряда
    if len(number) != len(digits):
        raise ValueError("разметка не совпадает с длиной числа")
    pos = 0
    labels = []
    for token in pieces(number):
        pos += len(token)
        labels.append(digits[pos - 1])
    return labels


def stage_labels(a, parts, terms, answer):
    labels = []
    for (block, offset), term in zip(parts, terms, strict=True):
        # приписанные нули и разделитель не участвуют в дополнительной ошибке
        digits = [-100] * offset + product_carries(str(a), str(block), str(a * block))
        labels.extend(token_carries(term, digits))
        labels.append(-100)
    labels.extend(token_carries(answer, sum_carries(terms, answer)))
    return labels


def fixed_target(row):
    if row["operation"] != "mul" or row["answer"] == "0":
        return row["target"], []

    # оставляем предыдущие шаги цепочки, разбираем только видимую пару
    *steps, answer = row["target"].split("=")
    if steps and re.fullmatch(r"\d+(?:\+\d+)+", steps[-1]):
        steps.pop()
    pair = steps[-1] if steps else row["expression"]
    if pair.count("*") != 1 or "+" in pair:
        return row["target"], []
    a, b = map(int, re.findall(r"\d+", pair))
    if str(a * b) != answer:
        raise ValueError("ошибка в последней паре множителей")
    if len(str(a)) < len(str(b)):
        a, b = b, a

    # при равной длине всегда раскладываем правый множитель
    prefix = "".join(s + "=" for s in steps)
    for width in range(1, len(str(b))):
        parts = blocks(b, width)
        if not 2 <= len(parts) <= 6:
            continue
        terms = [str(a * block) + "0" * offset for block, offset in parts]
        step = "+".join(terms)
        target = prefix + step + "=" + answer
        if len(pieces(target)) + 1 <= LIMIT and partition(step) == "train":
            labels = stage_labels(a, parts, terms, answer)
            return target, labels

    # если разложение не подходит, сохраняем ответ без смены стороны
    return prefix + answer, []


class CarryTrainer(nn.Module):
    def __init__(self, model, weight):
        super().__init__()
        self.model = model
        self.head = nn.Linear(model.config.hidden_size, CLASSES, bias=False)
        self.weight = weight

    def forward(self, inputs, labels, carries):
        # обе головы предсказывают следующий разряд из одной и той же позиции
        hidden = self.model.model(input_ids=inputs, use_cache=False).last_hidden_state[:, :-1]
        logits = self.model.lm_head(hidden)
        digit_loss = F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].reshape(-1))
        predicted = self.head(hidden).flatten(0, 1)
        expected = carries[:, 1:].reshape(-1)
        count = expected.ne(-100).sum()
        total = F.cross_entropy(predicted, expected, reduction="sum")
        correct = predicted.detach().argmax(-1).eq(expected).sum()
        loss = digit_loss + self.weight * total / count.clamp_min(1)
        return loss, torch.stack((digit_loss.detach(), total.detach(), count, correct))
