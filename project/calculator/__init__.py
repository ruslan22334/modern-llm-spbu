"""общие пути и ограничения из задания"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/data"
RESULTS = ROOT / "results"
SPEC = json.loads((ROOT / "benchmark/spec.json").read_text(encoding="utf-8"))
STRUCTURES = ("simple", "chain", "grouped", "nested")
MAX_VALUE = int(SPEC["max_abs_intermediate"])
LIMIT = SPEC["generation"]["max_new_tokens"]
PARTS = ("base", "b", "c", "d")


def load_config(name):
    if name == "curriculum":
        name = "baseline"
    return json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
