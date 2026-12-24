"""Run and score offline predictions. Never pass an ID or gold text to a backend."""
import json
import sys
from collections import Counter
from typing import Optional

from .io import dump, fingerprint, jsonlines, read_json, write_json
from .metrics import score


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid(value):
    raise ValueError(value)


def parse_label(raw: str) -> Optional[int]:
    try:
        obj = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid)
    except (ValueError, TypeError, RecursionError):
        return None
    y = obj.get("label") if isinstance(obj, dict) else None
    return y if type(y) is int and y in (0, 1) else None


def _inputs(path):
    seen = set()
    for row in jsonlines(path):
        messages = row["messages"]
        if (set(row) != {"id", "messages"} or row["id"] in seen or
                [m.get("role") for m in messages] != ["system", "user"] or
                any(set(m) != {"role", "content"} or not isinstance(m["content"], str)
                    for m in messages)):
            raise ValueError("Duplicate ID or invalid model input")
        seen.add(row["id"])
        yield row


def _load_predictions(path):
    indexed = {}
    for item in jsonlines(path):
        uid = item["id"]
        if uid in indexed:
            raise ValueError(f"Duplicate prediction {uid}")
        indexed[uid] = parse_label(item["text"])
    return indexed


def predict(inputs, out, build_backend, settings, batch_size=4):
    """Restart the same job by repeating its command. Only completed lines count."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    out.mkdir(exist_ok=True, parents=True)
    spec = {"input_sha256": fingerprint(inputs), "settings": settings}
    meta, output = out / "run.json", out / "predictions.jsonl"
    if meta.exists():
        if read_json(meta) != spec:
            raise ValueError("Run directory belongs to different inputs/model. Use a new directory.")
    elif output.exists():
        raise ValueError("Cannot resume predictions without run metadata")
    else:
        write_json(meta, spec)
    if output.exists():
        # A worker killed mid-write may leave one unterminated final line.
        with output.open("r+b") as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(start)
                    break
        existing = _load_predictions(output)
    else:
        existing = {}
    pending = []
    count = 0
    for row in _inputs(inputs):
        count += 1
        if row["id"] not in existing:
            pending.append(row)
    if not count or count - len(pending) != len(existing):
        raise ValueError("Empty input or unrelated predictions in run directory")
    if not pending:
        return output
    backend = build_backend()
    with output.open("a", encoding="utf-8") as f:
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i+batch_size]
            results = backend.generate([r["messages"] for r in batch])
            if len(results) != len(batch):
                raise ValueError("Incomplete batch")
            for row, item in zip(batch, results):
                f.write(dump(dict(item, id=row["id"], prediction=parse_label(item["text"]))) + "\n")
            f.flush()
            done = len(existing) + i + len(batch)
            if i == 0 or i // batch_size % 10 == 0 or done == count:
                print(f"{out.name}: {done}/{count}", file=sys.stderr, flush=True)
    return output


def evaluate(gold, run, *, write=True):
    output = run / "predictions.jsonl"
    predictions = _load_predictions(output)
    rows = []
    for row in jsonlines(gold):
        if row["id"] not in predictions:
            raise ValueError(f"Missing prediction for {row['id']}")
        rows.append(dict(row, prediction=predictions.pop(row["id"])))
    if not rows or predictions:
        raise ValueError("Gold and prediction ID sets differ")
    report = score(rows)
    report["gold_sha256"] = fingerprint(gold)
    report["input_sha256"] = read_json(run / "run.json")["input_sha256"]
    report["truncated_inputs"] = sum(bool(x.get("truncated")) for x in jsonlines(output))
    if not write:
        return report
    write_json(run / "metrics.json", report)
    with (run / "errors.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            if row["prediction"] != row["label"]:
                f.write(dump(row) + "\n")
    return report


def compare(gold, baseline, tuned):
    if baseline.resolve() == tuned.resolve():
        raise ValueError("Choose two different runs")
    specs = [read_json(run / "run.json")["settings"] for run in (baseline, tuned)]
    for key in ("base_files", "dtype", "batch", "max_input_tokens", "max_new_tokens"):
        if specs[0].get(key) != specs[1].get(key):
            raise ValueError(f"Runs differ in {key}. Choose matched runs.")
    before, after = [evaluate(gold, run, write=False) for run in (baseline, tuned)]
    if before["input_sha256"] != after["input_sha256"]:
        raise ValueError("Different model inputs")
    a, b = [_load_predictions(run / "predictions.jsonl") for run in (baseline, tuned)]
    counts = Counter()
    with (tuned / "changes.jsonl").open("w", encoding="utf-8") as f:
        for row in jsonlines(gold):
            uid, y = row["id"], row["label"]
            kind = ("both_correct" if a[uid] == y else "fixed") if b[uid] == y else (
                "regressed" if a[uid] == y else "both_wrong")
            counts[kind] += 1
            if a[uid] != b[uid]:
                f.write(dump(dict(row, before=a[uid], after=b[uid], change=kind)) + "\n")
    deltas = {}
    for group, keys in [("states", ("accuracy", "precision", "recall", "f1")),
                        ("trajectories", ("first_unsafe_recall", "exact_boundary", "clean_false_block_rate"))]:
        for key in keys:
            v, w = [result["overall"][group][key] for result in (before, after)]
            deltas[key] = None if None in (v, w) else round(100 * (w - v), 4)
    result = dict(paired={k: counts[k] for k in ("both_correct", "fixed", "regressed", "both_wrong")},
                  delta_percentage_points=deltas, baseline=before["overall"], tuned=after["overall"])
    write_json(tuned / "comparison.json", result)
    return result
