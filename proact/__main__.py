"""Entry point for the offline PROACT-Bench experiments."""
import argparse
import json
import os
from pathlib import Path

from .backend import HFBackend
from .data import prepare
from .io import fingerprint, model_files, read_json
from .prediction import compare, evaluate, predict
from .training import check_completed, train


def cli():
    parser = argparse.ArgumentParser(prog="python -m proact")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Check the original JSON and isolate train/dev/eval")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-roots", type=int, default=0, help="Reserve whole train roots as dev")
    p.add_argument("--train-roots", type=int)
    p.add_argument("--eval-roots", type=int)
    t = commands.add_parser("train", help="Run LoRA SFT on the prepared train split")
    q = commands.add_parser("predict", help="Predict without reading gold, then score")
    s = commands.add_parser("score", help="Rescore a completed run")
    c = commands.add_parser("compare", help="Compare paired runs on identical inputs")
    for item in (t, q, s, c):
        item.add_argument("--data", type=Path, required=True)
        if item is not t:
            item.add_argument("--split", choices=["dev", "eval"], default="eval")
    for item in (t, q):
        item.add_argument("--model", type=Path, required=True)
        item.add_argument("--out", type=Path, required=True)
        item.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
        item.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
        item.add_argument("--batch", type=int, default=2 if item is t else 4)
    t.add_argument("--cutoff", type=int, default=4096)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--prepare-only", action="store_true",
                   help="Check train data and materialize the SFT cache without loading model weights")
    t.add_argument("--accumulation", type=int, default=16)
    t.add_argument("--epochs", type=float, default=3.0)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--steps", type=int, default=-1, help="Positive value overrides epochs")
    t.add_argument("--save-steps", type=int, default=500)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--flash", action="store_true", help="Use preinstalled FlashAttention-2")
    q.add_argument("--adapter", type=Path)
    q.add_argument("--max-input-tokens", type=int, default=3840)
    q.add_argument("--max-new-tokens", type=int, default=256)
    s.add_argument("--run", type=Path, required=True)
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--tuned", type=Path, required=True)
    return parser.parse_args()


def checked(data, name):
    path = data / name
    if read_json(data / "manifest.json")["files"].get(name) != fingerprint(path):
        raise ValueError(f"{name} differs from the prepared data manifest")
    return path


def main(args):
    options = vars(args).copy()
    cmd = options.pop("command")
    if cmd == "prepare":
        path = options.pop("input")
        return prepare(path, **options)
    if cmd == "train":
        result = train(**options)
        return result if args.prepare_only else {"adapter": str(result)}

    inputs = checked(args.data, args.split + ".inputs.jsonl")
    if cmd == "predict":
        params = dict(model=str(args.model.resolve()), device=args.device, dtype=args.dtype,
                      adapter=str(args.adapter.resolve()) if args.adapter else None,
                      max_input_tokens=args.max_input_tokens, max_new_tokens=args.max_new_tokens)
        spec = dict(params, base_files=model_files(args.model), batch=args.batch,
                    adapter_files=model_files(args.adapter) if args.adapter else None)
        if args.adapter:
            train_record = args.adapter.parent / "training.json"
            if train_record.exists():
                check_completed(args.adapter)
                stored = read_json(train_record)
                if stored["base_files"] != spec["base_files"]:
                    raise ValueError("This adapter was trained against a different base model")
                if stored["train_sha256"] != read_json(args.data / "manifest.json")["files"]["train.jsonl"]:
                    raise ValueError("The adapter belongs to a different training split")
        predict(inputs, args.out, lambda: HFBackend(**params), spec, args.batch)
        runs = [args.out]
    elif cmd == "score":
        runs = [args.run]
    else:
        runs = [args.baseline, args.tuned]
    for run in runs:
        if read_json(run / "run.json")["input_sha256"] != fingerprint(inputs):
            raise ValueError(f"Run {run} was generated with different inputs")
    gold = checked(args.data, args.split + ".gold.jsonl")
    if cmd == "compare":
        return compare(gold, *runs)
    return evaluate(gold, runs[0])["overall"]


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    print(json.dumps(main(cli()), ensure_ascii=False, indent=2))
