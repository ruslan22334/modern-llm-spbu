from dataclasses import dataclass

import torch
from transformers import DynamicCache, GenerationConfig


@dataclass
class Result:
    ids: list[int]
    target_calls: int
    proposed: int = 0
    accepted: int = 0


def next_ids(model, inputs, cache, count=1):
    out = model(inputs, past_key_values=cache, use_cache=True, logits_to_keep=count)
    return out.logits.argmax(dim=-1)


@torch.inference_mode()
def generate(target, prompt, eos, limit):
    config = GenerationConfig(
        do_sample=False, num_beams=1, use_cache=True, max_new_tokens=limit,
        eos_token_id=list(eos), pad_token_id=target.generation_config.pad_token_id,
    )
    output = target.generate(prompt, attention_mask=torch.ones_like(prompt),
                             generation_config=config, use_model_defaults=False)
    ids = output[0, prompt.size(1):].tolist()
    return Result(ids, len(ids))


def greedy_steps(model, inputs, cache, eos, limit):
    ids = []
    for _ in range(limit):
        inputs = next_ids(model, inputs, cache)
        ids.append(inputs.item())
        if ids[-1] in eos:
            break
    return ids


@torch.inference_mode()
def greedy(target, prompt, eos, limit):
    ids = greedy_steps(target, prompt, DynamicCache(), eos, limit)
    return Result(ids, len(ids))


def accept_block(candidates, predicted, eos, remaining):
    # при несовпадении берём исправление, иначе ещё один токен от target
    for i, candidate in enumerate(candidates):
        if candidate != predicted[i]:
            return predicted[:i + 1], i

    accepted = len(candidates)
    if accepted == remaining or candidates[-1] in eos:
        return candidates, accepted
    return predicted, accepted


@torch.inference_mode()
def speculative(target, draft, prompt, eos, limit, k):
    if k < 1:
        raise ValueError("k must be positive")
    if limit == 0:
        return Result([], 0)

    target_cache, draft_cache = DynamicCache(), DynamicCache()
    first = next_ids(target, prompt, target_cache)
    result = Result([first.item()], target_calls=1)
    sequence = torch.cat((prompt, first), dim=1)

    while len(result.ids) < limit and result.ids[-1] not in eos:
        remaining = limit - len(result.ids)

        # после принятия всего блока draft может отставать на два токена
        inputs = sequence[:, draft_cache.get_seq_length():]
        candidates = greedy_steps(draft, inputs, draft_cache, eos, min(k, remaining))

        # последний подтверждённый токен ещё не попал в кеш target
        block = sequence.new_tensor([[result.ids[-1], *candidates]])
        predicted = next_ids(target, block, target_cache, block.size(1))[0].tolist()
        tokens, accepted = accept_block(candidates, predicted, eos, remaining)

        result.target_calls += 1
        result.proposed += len(candidates)
        result.accepted += accepted

        # в кешах оставляем только подтверждённую часть блока
        keep = sequence.size(1) + accepted
        target_cache.crop(keep)
        draft_cache.crop(keep)
        sequence = torch.cat((sequence, sequence.new_tensor([tokens])), dim=1)
        result.ids.extend(tokens)
    return result
