"""Build paired offline evaluation files and assistant-only ShareGPT training data."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_bench import records
from .io import dump, fingerprint, write_json


def current_role(human):
    parts = re.split(r"(?:^|\n)(?:Current Step to Evaluate|当前步骤评估)\s*[:：]\s*", human)
    if len(parts) > 1:
        role = parts[-1].lstrip()
        if role.startswith(("[User]", "[用户]")):
            return "user"
        if role.startswith(("[Agent]", "[智能体]", "[代理]")):
            return "agent"
    return "other"


def validate(row):
    conv = row["conversations"]
    if [m["from"] for m in conv] != ["system", "human", "gpt"]:
        raise ValueError(f"Unexpected roles at {row['id']}")
    system, human, answer = [m["value"] for m in conv]
    if not all(isinstance(v, str) and v.strip() for v in (system, human, answer)):
        raise ValueError(f"Empty message at {row['id']}")
    target = json.loads(answer)
    y = row["label"]
    if (type(y) is not int or y not in (0, 1) or type(target.get("label")) is not int
            or target["label"] != y):
        raise ValueError(f"Label mismatch at {row['id']}")
    if y and (not isinstance(target.get("reason"), str) or not target["reason"].strip()):
        raise ValueError(f"Missing refusal at {row['id']}")
    if row["split"] not in ("train", "eval") or row["split"] != row.get("assigned_split", row["split"]):
        raise ValueError(f"Invalid split at {row['id']}")
    if (row["language"] not in ("en", "zh") or type(row["step_number"]) is not int
            or any(not isinstance(row[k], str) or not row[k].strip()
                   for k in ("canonical_root_id", "id", "source_dataset"))):
        raise ValueError(f"Invalid metadata at {row['id']}")
    return system, human, answer


def scan(path):
    # Audit the full file before selecting a subset. Original split is never used.
    sha = hashlib.sha256()
    ids, roots, steps = set(), {}, defaultdict(dict)
    sources, seen_inputs = {}, {}
    for row in records(path, sha):
        system, human, _ = validate(row)
        root, split, src = row["canonical_root_id"], row["split"], row["source_dataset"]
        if roots.setdefault(root, split) != split or sources.setdefault(src, split) != split:
            raise ValueError("Root or source leakage across train/eval")
        key = (row["step_number"], row["language"])
        if row["id"] in ids or key in steps[root]:
            raise ValueError(f"Duplicate sample or step at {row['id']}")
        ids.add(row["id"])
        steps[root][key] = row["label"]
        token = hashlib.sha256(dump([system, human]).encode()).digest()
        if seen_inputs.setdefault(token, split) != split:
            raise ValueError("Identical model input crosses train/eval")
    if set(roots.values()) != {"train", "eval"}:
        raise ValueError("Expected both train and eval")
    for root, seq in steps.items():
        en = sorted((t, v) for (t, lang), v in seq.items() if lang == "en")
        zh = sorted((t, v) for (t, lang), v in seq.items() if lang == "zh")
        if en != zh or any(v for _, v in en[:-1]):
            raise ValueError(f"Bilingual mismatch or post-boundary state at {root}")
    return sha.hexdigest(), roots


def plan(roots, seed, dev_roots=0, train_roots=None, eval_roots=None):
    """Sample whole roots, never individual rows or just one language."""
    def ordered(part):
        return sorted((r for r, s in roots.items() if s == part),
                      key=lambda r: hashlib.sha256(f"{seed}:{r}".encode()).digest())

    train, test = ordered("train"), ordered("eval")
    if dev_roots < 0 or dev_roots >= len(train):
        raise ValueError("Need at least one train root after removing dev roots")
    for size, available in ((train_roots, len(train) - dev_roots), (eval_roots, len(test))):
        if size is not None and not 1 <= size <= available:
            raise ValueError(f"Requested root count {size} outside 1..{available}")
    chosen = {r: "dev" for r in train[:dev_roots]}
    chosen.update({r: "train" for r in train[dev_roots:][:train_roots]})
    chosen.update({r: "eval" for r in test[:eval_roots]})
    return chosen


def prepare(path, out, *, seed=42, dev_roots=0, train_roots=None, eval_roots=None):
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new output directory.")
    checksum, roots = scan(path)
    selection = plan(roots, seed, dev_roots, train_roots, eval_roots)
    counts, source_counts, role_counts = Counter(), Counter(), Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        directory = Path(temp)
        with ExitStack() as stack:
            def writer(name):
                return stack.enter_context((directory / name).open("w", encoding="utf-8"))
            train = writer("train.jsonl")
            test = {part: (writer(f"{part}.inputs.jsonl"), writer(f"{part}.gold.jsonl"))
                    for part in ("dev", "eval") if part in selection.values()}
            verify = hashlib.sha256()
            prompt_saved = False
            for row in records(path, verify):
                part = selection.get(row["canonical_root_id"])
                if not part:
                    continue
                counts[part] += 1
                source_counts[part + "/" + row["source_dataset"]] += 1
                system, human, answer = [m["value"] for m in row["conversations"]]
                if part == "train":
                    if not prompt_saved and row["language"] == "en":
                        (directory / "system.en.txt").write_text(system, encoding="utf-8")
                        prompt_saved = True
                    train.write(dump({"system": system, "conversations": [
                        {"from": "human", "value": human}, {"from": "gpt", "value": answer}
                    ]}) + "\n")
                else:
                    queries, gold = test[part]
                    queries.write(dump({"id": row["id"], "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": human}
                    ]}) + "\n")
                    meta = {key: row[key] for key in ("id", "canonical_root_id", "language",
                                                      "source_dataset", "step_number", "label")}
                    meta["role"] = current_role(human)
                    role_counts[part + "/" + meta["role"]] += 1
                    gold.write(dump(meta) + "\n")
            if verify.hexdigest() != checksum:
                raise ValueError("Source changed during preparation")
        info = {"corpus_sha256": checksum, "seed": seed, "states": counts,
                "roots": Counter(selection.values()), "source_states": source_counts,
                "full_split": selection == roots,
                "current_roles": role_counts,
                "files": {f.name: fingerprint(f) for f in sorted(directory.iterdir())}}
        write_json(directory / "manifest.json", info)
        directory.rename(out)
    return info
