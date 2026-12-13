import gzip
import hashlib
import json
import time
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "config.json").read_text())
SOURCE = CONFIG["data"]
SESSION = requests.Session()
retry = Retry(total=6, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
SESSION.mount("https://", HTTPAdapter(max_retries=retry))


def page(offset):
    cache = DATA / "raw" / f"{offset}.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)

    params = {k: SOURCE[k] for k in ("dataset", "config", "split")}
    for attempt in range(6):
        start = time.monotonic()
        r = SESSION.get("https://datasets-server.huggingface.co/rows",
                        params={**params, "offset": offset, "length": 100}, timeout=60)
        if r.status_code != 429:
            break
        wait = max(30, int(r.headers.get("Retry-After", 0)), 15 * 2**attempt)
        print(f"rate limited at {offset}, waiting {wait}s", flush=True)
        time.sleep(wait)
    r.raise_for_status()
    if r.headers.get("X-Revision") != SOURCE["revision"]:
        raise ValueError("dataset revision changed")
    rows = r.json()["rows"]
    if [row["row_idx"] for row in rows] != list(range(offset, offset + 100)):
        raise ValueError(f"incomplete page at {offset}")
    texts = [row["row"]["text"] for row in rows if "text" not in row["truncated_cells"]]
    with gzip.open(cache.with_suffix(".tmp"), "wt", encoding="utf-8", compresslevel=2) as f:
        json.dump(texts, f, ensure_ascii=False)
    cache.with_suffix(".tmp").replace(cache)
    time.sleep(max(0, 1.3 - (time.monotonic() - start)))
    return texts


def split(digest):
    p = int.from_bytes(digest[:8], "big") / 2**64
    fraction = SOURCE["eval_fraction"]
    if p < fraction:
        return "validation"
    if p < 2 * fraction:
        return "test"
    return "train"


def documents():
    seen = set()
    for offset in range(0, 500000, 100):
        batch = []
        for text in page(offset):
            digest = hashlib.sha256(text.encode()).digest()
            if text.strip() and digest not in seen:
                seen.add(digest)
                batch.append((split(digest), text))
        yield batch


def train_tokenizer(batches):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=CONFIG["model"]["vocab"], special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    train = (text for batch in batches for name, text in batch if name == "train")
    tokenizer.train_from_iterator(islice(train, SOURCE["tokenizer_docs"]), trainer)
    tokenizer.save(str(DATA / "tokenizer.json"))
    return tokenizer


def main():
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    if (DATA / "manifest.json").exists():
        raise FileExistsError("data already prepared")
    batches = documents()
    initial = []
    while sum(name == "train" for batch in initial for name, _ in batch) < SOURCE["tokenizer_docs"]:
        initial.append(next(batches))
        if len(initial) % 10 == 0:
            print(f"tokenizer: {len(initial)} pages", flush=True)
    tokenizer = train_tokenizer(initial)
    eos = tokenizer.token_to_id("<|endoftext|>")
    limits = {"train": SOURCE["train_tokens"], "validation": SOURCE["eval_tokens"], "test": SOURCE["eval_tokens"]}
    counts = dict.fromkeys(limits, 0)
    docs = dict.fromkeys(limits, 0)
    hashes = {name: hashlib.sha256() for name in limits}
    with ExitStack() as stack:
        files = {k: stack.enter_context((DATA / f"{k}.bin").open("wb")) for k in limits}
        for i, batch in enumerate(chain(initial, batches), 1):
            batch = [(k, text) for k, text in batch if counts[k] <= limits[k]]
            if not batch:
                continue
            encoded = tokenizer.encode_batch([text for _, text in batch])
            for (k, _), enc in zip(batch, encoded):
                # один дополнительный токен нужен для сдвига targets
                n = limits[k] + 1 - counts[k]
                if n <= 0:
                    continue
                ids = np.asarray((enc.ids + [eos])[:n], dtype="<u2")
                files[k].write(ids.tobytes())
                hashes[k].update(ids.tobytes())
                counts[k] += len(ids)
                docs[k] += 1
            if i % 25 == 0:
                print(i, counts, flush=True)
            if all(counts[k] > limits[k] for k in limits):
                break
        else:
            raise RuntimeError("not enough data")
    manifest = dict(source=SOURCE, documents=docs, tokens=counts,
                    sha256={k: h.hexdigest() for k, h in hashes.items()},
                    tokenizer_sha256=hashlib.sha256((DATA / "tokenizer.json").read_bytes()).hexdigest())
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
