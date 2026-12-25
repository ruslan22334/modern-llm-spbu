"""кодирование обучающих задач и порядок показа для Qwen3"""
import json
import random
from array import array
from collections import defaultdict

import numpy as np
import torch

from . import LIMIT, SPEC
from .checks import check_row
from .model import PLACES, encode_digits, pieces


def encode_file(path, tokenizer, options, size):
    shared = options.get("shared_places", False)
    carry = options.get("carry_weight", 0) > 0
    if options["compact"] == shared or carry != options.get("fixed_side", False):
        raise ValueError("проверьте настройки токенизации и переносов")
    vocab = tokenizer.get_vocab()
    if shared:
        rng = random.Random(options["shift_seed"] + size)
        assert vocab == PLACES
    if carry:
        from .staged import fixed_target

    width = (1 + max(op["max_chars"] for op in SPEC["operations"].values()) + LIMIT + 15) // 16 * 16
    dtype = np.int16 if len(vocab) > 128 else np.int8
    x = np.full((size, width), tokenizer.pad_token_id, dtype=dtype)
    y = np.full_like(x, -100)
    if carry:
        carries = np.full((size, width), -100, dtype=np.int8)
    lengths = np.empty(size, dtype=np.int64)
    count = 0
    with path.open(encoding="utf-8") as src:
        for i, line in enumerate(src):
            if i >= size:
                raise ValueError(f"лишние примеры в {path}")
            row = json.loads(line)
            prompt, target = row["prompt"], row["target"]
            if carry:
                target, seq = fixed_target(row)
                if target != row["target"]:
                    check_row(dict(row, target=target), "train", set(), count_tokens=lambda s: len(pieces(s)))
            if shared:
                # половина строк с обычной нумерацией, в остальных тренируем и дальние метки
                shift = rng.randrange(1, 40) if rng.getrandbits(1) else 0
                prefix = encode_digits(prompt, shift)
                labels = encode_digits(target, shift)
            else:
                prefix = [vocab[s] for s in pieces(prompt)]
                labels = [vocab[s] for s in pieces(target)]
            labels.append(tokenizer.eos_token_id)
            if len(labels) > LIMIT or len(prefix) + len(labels) > width:
                raise ValueError(f"превышен лимит в строке {i}")
            # сверяем быстрое кодирование с тем, которое увидит оценщик
            if i % 100000 == 0:
                assert tokenizer(prompt, add_special_tokens=False).input_ids == (encode_digits(prompt) if shared else prefix)
                assert tokenizer(target, add_special_tokens=False).input_ids == (encode_digits(target) if shared else labels[:-1])
                assert tokenizer.decode(prefix, clean_up_tokenization_spaces=False) == prompt
                assert tokenizer.decode(labels[:-1], clean_up_tokenization_spaces=False) == target
            end = len(prefix) + len(labels)
            x[i, :end] = prefix + labels
            y[i, len(prefix):end] = labels
            if carry and seq:
                # метки выровнены по концу решения, без EOS
                if len(seq) >= len(labels):
                    raise ValueError("слишком много меток переноса")
                carries[i, end-1-len(seq):end-1] = seq
            lengths[i] = end
            count += 1
    if count != size:
        raise ValueError(f"прочитано {count} из {size} строк")
    width = (int(lengths.max()) + 15) // 16 * 16
    tensors = (torch.from_numpy(x[:, :width]).contiguous(), torch.from_numpy(y[:, :width]).contiguous(),
               torch.from_numpy(lengths))
    if carry:
        return (*tensors, torch.from_numpy(carries[:, :width]).contiguous())
    return tensors


def join_data(first, second, pad_id):
    x, y, lengths, *aux = first
    x2, y2, lengths2, *aux2 = second
    assert len(lengths) == len(lengths2)
    width = max(x.size(1), x2.size(1))

    def join(a, b, pad):
        return torch.cat([torch.nn.functional.pad(t, (0, width - t.size(1)), value=pad)
                          for t in (a, b)])

    result = join(x, x2, pad_id), join(y, y2, -100), torch.cat((lengths, lengths2))
    return (*result, *(join(a, b, -100) for a, b in zip(aux, aux2, strict=True)))


def longest_quarter(folders, seed):
    bins = defaultdict(lambda: defaultdict(lambda: array("I")))
    index = 0
    for folder in folders:
        with (folder / "train.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["operation"], row["structure"]
                bins[key][row["n_chars"]].append(index)
                index += 1

    rng = random.Random(seed)
    repeat = []
    for lengths in bins.values():
        left, rest = divmod(sum(map(len, lengths.values())), 4)
        if rest:
            raise ValueError("группа не делится на четыре")
        for length in sorted(lengths, reverse=True):
            ids = lengths[length]
            if len(ids) >= left:
                repeat.extend(rng.sample(ids, left))
                break
            repeat.extend(ids)
            left -= len(ids)
    return repeat


def training_order(lengths, size, seed, epoch, repeat):
    # за один цикл каждый пример встречается один раз, самые длинные дважды
    parts, rest = divmod(len(lengths) + len(repeat), size)
    if rest or not parts:
        raise ValueError("неполная часть обучающей выборки")
    cycle, part = divmod(epoch - 1, parts)
    shuffled = list(range(len(lengths))) + repeat
    random.Random(seed + cycle + 1).shuffle(shuffled)
    return shuffled[part * size:(part + 1) * size]


def plan(lengths, order, size, seed):
    # перемешиваем батчи после сортировки внутри групп, чтобы не было учебного плана по длине
    ids = torch.as_tensor(order, dtype=torch.long)
    groups = []
    for group in ids.split(size * 16):
        groups.append(group[lengths[group].argsort(stable=True)])
    batches = torch.cat(groups).view(-1, size)
    gen = torch.Generator().manual_seed(seed)
    return batches[torch.randperm(len(batches), generator=gen)]
