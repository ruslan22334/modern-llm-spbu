import argparse
from collections import Counter
import json
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


EMOTIONS = ("sadness", "joy", "love", "anger", "fear", "surprise")
INSTRUCTION = (
    "Classify the emotion in the user text. "
    f"Reply with exactly one label: {', '.join(EMOTIONS)}."
)


def prompt_for(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION},
         {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def read_split(config, split, data_dir):
    if data_dir is not None:
        dataset = load_dataset("parquet", data_files={split: str(data_dir / f"{split}.parquet")}, split=split)
    else:
        dataset = load_dataset(config["id"], config["subset"], split=split, revision=config["revision"])
    if tuple(dataset.features["label"].names) != EMOTIONS:
        raise ValueError("unexpected label order in dataset")
    return dataset


def prepare_split(config, split, data_dir, tokenizer, seed):
    dataset = read_split(config, split, data_dir)
    count = config[f"{split}_examples"]
    dataset = dataset.shuffle(seed=seed).select(range(count))

    def format_example(example):
        return {
            "prompt": prompt_for(tokenizer, example["text"]),
            "completion": EMOTIONS[example["label"]] + tokenizer.eos_token,
        }

    return dataset.map(format_example, remove_columns=dataset.column_names)


def check_loss_mask(trainer, tokenizer, source):
    eos_id = tokenizer.eos_token_id
    for row, example in zip(trainer.train_dataset, source, strict=True):
        label = example["completion"].removesuffix(tokenizer.eos_token)
        mask = row["completion_mask"]
        start = mask.index(1)
        if start == 0 or any(value != 1 for value in mask[start:]):
            raise RuntimeError("completion mask should select only the final answer")
        # trl's collator converts all unselected positions into ignored labels
        ids = row["input_ids"][start:]
        if ids[-1] != eos_id or tokenizer.decode(ids[:-1]) != label:
            raise RuntimeError(f"unexpected supervised tokens for {label}")
    sample = trainer.data_collator([trainer.train_dataset[0]])
    first = trainer.train_dataset[0]
    expected = [token if active else -100 for token, active in zip(first["input_ids"], first["completion_mask"], strict=True)]
    if sample["labels"][0].tolist() != expected:
        raise RuntimeError("collator did not mask the prompt")
    print(f"Checked completion masks for {len(source)} training examples", flush=True)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train(args, config, tokenizer, model, dtype):
    training = config["training"]
    seed = training["seed"]
    set_seed(seed)
    train_set = prepare_split(config["data"], "train", args.data_dir, tokenizer, seed)
    validation = prepare_split(config["data"], "validation", args.data_dir, tokenizer, seed)
    model.config.use_cache = False
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            **training,
            output_dir=str(args.output / "trainer"),
            completion_only_loss=True,
            max_length=None,
            eos_token=tokenizer.eos_token,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            optim="adamw_torch",
            eval_strategy="epoch",
            logging_steps=25,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
        processing_class=tokenizer,
        train_dataset=train_set,
        eval_dataset=validation,
        peft_config=LoraConfig(task_type=TaskType.CAUSAL_LM, **config["lora"]),
    )
    check_loss_mask(trainer, tokenizer, train_set)
    trainer.model.print_trainable_parameters()
    initial = trainer.evaluate()
    result = trainer.train()
    adapter = trainer.model.peft_config["default"]
    adapter.base_model_name_or_path = config["model"]["id"]
    adapter.revision = config["model"]["revision"]
    trainer.model.save_pretrained(args.output / "adapter")
    trainable, total = trainer.model.get_nb_trainable_parameters()
    save_json(args.output / "training.json", {
        "train_examples": len(train_set),
        "validation_examples": len(validation),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "initial_validation_loss": initial["eval_loss"],
        "steps": result.global_step,
        "device": torch.cuda.get_device_name(),
        "dtype": str(dtype),
        "log": trainer.state.log_history,
    })


def classification_metrics(truth, predicted):
    counts = Counter(zip(truth, predicted, strict=True))
    per_class = {}
    for label in EMOTIONS:
        correct = counts[label, label]
        support = sum(n for (gold, _), n in counts.items() if gold == label)
        predicted_count = sum(n for (_, answer), n in counts.items() if answer == label)
        denominator = support + predicted_count
        per_class[label] = {"support": support, "f1": (2 * correct / denominator) if denominator else 0.0}
    return {
        "examples": len(truth),
        "correct": sum(counts[label, label] for label in EMOTIONS),
        "accuracy": sum(counts[label, label] for label in EMOTIONS) / len(truth),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(EMOTIONS),
        "invalid_answers": sum(n for (_, answer), n in counts.items() if answer not in EMOTIONS),
        "per_class": per_class,
    }


@torch.inference_mode()
def evaluate(args, config, tokenizer, model):
    test = read_split(config["data"], "test", args.data_dir)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cuda").eval()
    tokenizer.padding_side = "left"
    batch_size = config["evaluation"]["batch_size"]
    predictions = []
    for start in range(0, len(test), batch_size):
        rows = test[start : start + batch_size]
        prompts = [prompt_for(tokenizer, text) for text in rows["text"]]
        batch = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        output = model.generate(
            **batch,
            max_new_tokens=config["evaluation"]["max_new_tokens"],
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        answer_ids = output[:, batch["input_ids"].size(1) :]
        predictions.extend(answer.strip() for answer in tokenizer.batch_decode(answer_ids, skip_special_tokens=True))
        if start % (10 * batch_size) == 0:
            print(f"Evaluated {len(predictions)}/{len(test)} examples", flush=True)
    truth = [EMOTIONS[label] for label in test["label"]]
    metrics = classification_metrics(truth, predictions)
    save_json(args.output / ("adapted.json" if args.adapter is not None else "baseline.json"), metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="local copy of the model at the configured revision")
    parser.add_argument("--data-dir", type=Path, help="local train.parquet, validation.parquet and test.parquet")
    parser.add_argument("--adapter", type=Path, help="load this adapter for evaluation")
    args = parser.parse_args()
    if args.mode == "train" and args.adapter is not None:
        parser.error("--adapter is for evaluation")
    if not torch.cuda.is_available():
        parser.error("this experiment requires an NVIDIA GPU with CUDA")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_ref = str(args.model_dir) if args.model_dir else config["model"]["id"]
    model_kwargs = {} if args.model_dir else {"revision": config["model"]["revision"]}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_ref, **model_kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        model_ref, torch_dtype=dtype, attn_implementation="sdpa", **model_kwargs
    )
    if args.mode == "train":
        train(args, config, tokenizer, model, dtype)
    else:
        evaluate(args, config, tokenizer, model)


if __name__ == "__main__":
    main()
