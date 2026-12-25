"""модели и токенизаторы, которые сохраняются в формате Hugging Face"""
import re

import torch
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                          Qwen3Config, Qwen3ForCausalLM)


SYMBOLS = list("0123456789+-*/()=") + ["<pad>", "<eos>", "<unk>"]
PAIRS = [f"{i:02d}" for i in range(100)]
ZEROES = ["0" * n for n in range(4, 19, 2)]
BLOCKS = r"(?:00){2,9}|[0-9]{1,2}|[^0-9]"
DIGITS = re.compile("[0-9]+")


# до 40 цифр во входных числах, вычислениях и ответе
MARKS = [""] + [chr(0xE000 + k) for k in range(1, 40)]
PLACES = {s: i for i, s in enumerate(SYMBOLS)}
for mark in MARKS[1:]:
    for digit in "0123456789":
        PLACES[mark + digit] = len(PLACES)

IDS = [[PLACES[mark + digit] for digit in "0123456789"] for mark in MARKS]


def reverse_rules(module):
    # ~ отделяет развёрнутую часть числа от остатка, ! отмечает сделанный шаг
    # обе метки служебные, в словаре и в арифметических выражениях их нет
    rules = [module.Replace(Regex(r"(?<![0-9])(?=[0-9])"), "~")]
    for _ in range(40):
        for d in "0123456789":
            last = Regex(r"~(?=[0-9]*" + d + r"(?![0-9]))")
            rules.append(module.Replace(last, d + "!"))
        rules.append(module.Replace(Regex(r"[0-9](?![0-9~!])"), ""))
        rules.append(module.Replace("!", "~"))
    rules.append(module.Replace("~", ""))
    return rules


def reverse_numbers(text):
    return DIGITS.sub(lambda match: match[0][::-1], text)


def pieces(text):
    # быстрый эквивалент нормализатора для подготовки обучающей выборки
    text = reverse_numbers(text)
    return re.findall(BLOCKS, text)


def encode_digits(text, shift=0):
    # все числа в одном примере отсчитывают разряды от общей метки
    ids = []
    place = shift
    for symbol in reverse_numbers(text):
        if symbol.isdigit():
            ids.append(IDS[place][ord(symbol) - 48])
            place = (place + 1) % len(IDS)
        else:
            ids.append(PLACES[symbol])
            place = shift
    return ids


def shared_tokenizer(context):
    backend = Tokenizer(models.WordLevel(PLACES, unk_token="<unk>"))
    rules = reverse_rules(normalizers)
    # идём от старшего разряда, чтобы уже вставленные метки не мешали счёту
    for k in range(len(MARKS) - 1, 0, -1):
        position = Regex(r"(?<![0-9]{%d})(?<=[0-9]{%d})(?=[0-9])" % (k + 1, k))
        rules.append(normalizers.Replace(position, MARKS[k]))
    backend.normalizer = normalizers.Sequence(rules)
    marker = f"[{MARKS[1]}-{MARKS[-1]}]"
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(marker + r"?[0-9]|[^0-9]"), behavior="isolated")
    # при чтении ответа снимаем метки и возвращаем обычный порядок цифр
    backend.decoder = decoders.Sequence([
        decoders.Fuse(), decoders.Replace(Regex(marker), ""), *reverse_rules(decoders)
    ])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
        model_max_length=context, model_input_names=["input_ids", "attention_mask"],
    )


def pair_tokenizer(context):
    vocab = {s: i for i, s in enumerate(SYMBOLS + PAIRS + ZEROES)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.normalizer = normalizers.Sequence(reverse_rules(normalizers))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(BLOCKS), behavior="isolated")
    backend.decoder = decoders.Sequence([decoders.Fuse(), *reverse_rules(decoders)])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
        model_max_length=context, model_input_names=["input_ids", "attention_mask"],
    )


def llama_tokenizer(context_length):
    vocab = {token: i for i, token in enumerate(SYMBOLS)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=context_length,
        model_input_names=["input_ids", "attention_mask"],
    )


def build_model(config):
    torch.manual_seed(config["seed"])
    arch = config["model"]
    context = arch["max_position_embeddings"]
    if config.get("architecture", "llama") == "llama":
        tok = llama_tokenizer(context)
        params = LlamaConfig(**arch, vocab_size=len(tok), pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id, bos_token_id=None)
        model = LlamaForCausalLM(params)
    else:
        fmt = config["number_format"]
        if config["architecture"] != "qwen3" or fmt.get("halves"):
            raise ValueError("неизвестный вариант модели")
        tok = shared_tokenizer(context) if fmt.get("shared_places") else pair_tokenizer(context)
        params = Qwen3Config(
            **arch, head_dim=arch["hidden_size"] // arch["num_attention_heads"],
            vocab_size=len(tok), pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            bos_token_id=None, rope_theta=10000.0, tie_word_embeddings=False,
            attention_dropout=0.0, use_sliding_window=False,
        )
        model = Qwen3ForCausalLM(params)
    if model.num_parameters() > 100_000_000:
        raise ValueError("модель превышает лимит в 100 млн параметров")
    return model, tok
