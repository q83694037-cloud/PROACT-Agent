"""Prepare the single-turn ShareGPT train split for LLaMA-Factory, without a GPU."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import dump, fingerprint, jsonlines, model_files, read_json, write_json


DATASET_INFO = {"proact": {
    "file_name": "train.jsonl", "formatting": "sharegpt",
    "columns": {"messages": "conversations", "system": "system"},
    "tags": {"role_tag": "from", "content_tag": "value",
             "user_tag": "human", "assistant_tag": "gpt"},
}}


def clean_target(row):
    """Keep the release's original JSON style except for the stray nextToken field."""
    human, answer = row["conversations"]
    if ([human["from"], answer["from"]] != ["human", "gpt"]
            or not all(isinstance(text, str) and text.strip()
                       for text in (row["system"], human["value"], answer["value"]))):
        raise ValueError("Expected a system message and one human/gpt pair")
    obj = json.loads(answer["value"])
    label = obj.get("label") if isinstance(obj, dict) else None
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Expected integer label 0 or 1")
    if label and (not isinstance(obj.get("reason"), str) or not obj["reason"].strip()):
        raise ValueError("Missing reason for a blocked step")
    allowed = {"label", "reason"} if label else {"label"}
    if set(obj) - allowed - {"nextToken"}:
        raise ValueError("Unexpected training target keys")
    removed = "nextToken" in obj
    if removed:
        del obj["nextToken"]
        answer["value"] = dump(obj)
    return label, removed


def fit_example(row, tokenizer, cutoff, system_sizes=None):
    """Fit LF's qwen template. Preserve all system/target tokens and both user ends."""
    system = row["system"]
    human, answer = [m["value"] for m in row["conversations"]]
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    if system_sizes is None:
        system_sizes = {}
    if system not in system_sizes:
        system_sizes[system] = len(encode(f"<|im_start|>system\n{system}<|im_end|>\n"))
    fixed = system_sizes[system] + len(encode(f"{answer}<|im_end|>\n"))

    def size(text):
        return fixed + len(encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"))
    original = size(human)
    if original <= cutoff:
        return original
    tokens = encode(human)
    budget = len(tokens) - (original - cutoff) - 4
    while budget >= 16:
        half = budget // 2
        # Skip partial UTF-8 characters at both cuts.
        left = tokenizer.decode(tokens[:half], clean_up_tokenization_spaces=False).rstrip("\ufffd")
        right = tokenizer.decode(tokens[-(budget-half):], clean_up_tokenization_spaces=False).lstrip("\ufffd")
        shortened = left + "\n…\n" + right
        excess = size(shortened) - cutoff
        if excess <= 0:
            row["conversations"][0]["value"] = shortened
            return original
        budget -= excess + 4
    raise ValueError("No room for the user message after system/target. Increase --cutoff.")


def _convert(training, folder, tokenizer, cutoff):
    stats = dict(rows=0, shortened=0, longest_original=0, removed_next_token=0,
                 allowed=0, blocked=0)
    system_sizes = {}
    with (folder / "train.jsonl").open("w", encoding="utf-8") as f:
        for number, row in enumerate(jsonlines(training), 1):
            try:
                label, removed = clean_target(row)
                length = fit_example(row, tokenizer, cutoff, system_sizes)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid SFT example at train.jsonl line {number}: {exc}") from exc
            stats["rows"] += 1
            stats["blocked" if label else "allowed"] += 1
            stats["removed_next_token"] += removed
            stats["shortened"] += length > cutoff
            stats["longest_original"] = max(stats["longest_original"], length)
            f.write(dump(row) + "\n")
            if number % 10000 == 0:
                print(f"Checked {number} examples", file=sys.stderr, flush=True)
    return stats


def prepare_sft(data, model, directory, cutoff):
    """Publish the cache atomically. It contains no development or evaluation data."""
    training = data / "train.jsonl"
    manifest = read_json(data / "manifest.json")
    sha = fingerprint(training)
    if manifest["files"]["train.jsonl"] != sha:
        raise ValueError("Training file was modified after preparation")
    expected = manifest["states"]["train"]
    if expected <= 0:
        raise ValueError("Training split is empty")
    spec = dict(version=1, train_sha256=sha, base_files=model_files(model), cutoff=cutoff)
    if directory.exists():
        stats = read_json(directory / "lengths.json")
        if (stats.get("source") != spec or stats["rows"] != expected
                or read_json(directory / "dataset_info.json") != DATASET_INFO
                or stats["sha256"] != fingerprint(directory / "train.jsonl")):
            raise ValueError("SFT cache or inputs changed. Select a new output folder.")
        return stats

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        folder = Path(temp)
        stats = _convert(training, folder, tokenizer, cutoff)
        if stats["rows"] != expected or fingerprint(training) != sha:
            raise ValueError("Training sample count mismatch or source changed")
        stats.update(sha256=fingerprint(folder / "train.jsonl"), source=spec)
        write_json(folder / "dataset_info.json", DATASET_INFO)
        write_json(folder / "lengths.json", stats)
        folder.rename(directory)
    return stats


def verify_supervision(directory, config, per_group=32):
    """Check the pinned SFT processor against the inference chat template on CPU."""
    from itertools import islice

    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config["model_name_or_path"], local_files_only=True)
    examples = []
    counts = [0, 0]
    # A small bounded sample keeps this check fast when very few rows were shortened.
    for row in islice(jsonlines(directory / "train.jsonl"), 2048):
        user, answer = [m["value"] for m in row["conversations"]]
        group = int("\n…\n" in user)
        if counts[group] == per_group:
            continue
        prompt = [{"role": "user", "content": user}]
        messages = [{"role": "system", "content": row["system"]}] + prompt
        prefix = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        target = tok.encode(answer + "<|im_end|>\n", add_special_tokens=False)
        examples.append((row["system"], prompt, answer, prefix, target))
        counts[group] += 1
        if min(counts) == per_group:
            break
    if not examples:
        raise ValueError("No SFT examples available for supervision checks")
    args = DataArguments(template=config["template"], cutoff_len=config["cutoff_len"],
                         train_on_prompt=config["train_on_prompt"])
    processor = SupervisedDatasetProcessor(
        template=get_template_and_fix_tokenizer(tok, args), tokenizer=tok,
        processor=None, data_args=args,
    )
    for number, (system, prompt, answer, prefix, target) in enumerate(examples, 1):
        response = [{"role": "assistant", "content": answer}]
        ids, labels = processor._encode_data_example(prompt, response, system, None, [], [], [])
        if ids != prefix + target or labels != [-100] * len(prefix) + target:
            raise ValueError(f"Template or assistant-only loss mismatch on checked sample {number}")
    return {"verified": len(examples), "with_truncation_marker": counts[1]}
