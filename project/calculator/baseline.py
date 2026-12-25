"""посимвольная Llama и эксперимент с порядком задач"""
import random
from tempfile import TemporaryDirectory

import torch

from benchmark.evaluate import generate_predictions, score_records


def epoch_order(rows, seed, epoch, sorted_epochs):
    indices = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(indices)
    if epoch <= sorted_epochs:
        # при одинаковой длине сохраняется случайный порядок
        indices.sort(key=lambda i: rows[i]["n_chars"])
    return indices


def make_batch(rows, tokenizer):
    texts = [row["prompt"] + row["answer"] + tokenizer.eos_token for row in rows]
    batch = tokenizer(
        texts, add_special_tokens=False, padding=True, padding_side="right", return_tensors="pt"
    )
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for label, row in zip(labels, rows):
        # один символ занимает один токен, сдвиг на шаг делает сама Llama
        label[:len(row["prompt"])] = -100
    batch["labels"] = labels
    return batch


def encode(rows, tokenizer):
    # токенизируем один раз, перед каждым шагом отрезаем лишний паддинг
    lengths = torch.tensor([len(r["prompt"]) + len(r["answer"]) + 1 for r in rows])
    width = int(lengths.max())
    if width > tokenizer.model_max_length:
        raise ValueError("пример длиннее контекста модели")
    shape = (len(rows), width)
    tokens = torch.full(shape, tokenizer.pad_token_id)
    labels = torch.full(shape, -100)
    for start in range(0, len(rows), 2048):
        batch = make_batch(rows[start:start + 2048], tokenizer)
        n, size = batch.input_ids.shape
        tokens[start:start + n, :size] = batch.input_ids
        labels[start:start + n, :size] = batch.labels
    return tokens, labels, lengths


def validate(model, tokenizer, rows, batch_size, folder):
    # используем тот же способ загрузки и генерации, что и при итоговой проверке
    with TemporaryDirectory(dir=folder) as tmp:
        model.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
        predictions, _ = generate_predictions(rows, tmp, device=model.device.type, batch_size=batch_size)
    metrics, _ = score_records(rows, predictions)
    return metrics["overall"]
