"""Audit the released one-object-per-line PROACT-Bench JSON array. No data export."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def records(path, checksum):
    """Read the array without loading the full corpus. Reject partial files."""
    with path.open("rb") as f:
        head = f.readline()
        checksum.update(head)
        if head.strip() != b"[":
            raise ValueError("Expected '[' on the first line of the PROACT-Bench array")
        previous_comma = None
        for line_no, line in enumerate(f, 2):
            checksum.update(line)
            data = line.strip()
            if not data:
                continue
            if data == b"]":
                tail = f.read()
                checksum.update(tail)
                if previous_comma or tail.strip():
                    raise ValueError("Trailing comma or extra content after array")
                return
            if previous_comma is False:
                raise ValueError(f"Missing comma before line {line_no}")
            previous_comma = data.endswith(b",")
            yield json.loads(data.removesuffix(b","))
    raise ValueError("Incomplete array")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def audit(path):
    sha = hashlib.sha256()
    ids, keys = set(), set()
    columns = None
    splits, sources = defaultdict(Counter), defaultdict(Counter)
    system = defaultdict(set)
    roots = defaultdict(list)
    original = defaultdict(set)
    metrics = Counter()
    extras = Counter()
    inputs = {"train": Counter(), "eval": Counter()}
    tasks = defaultdict(set)
    user_checks = defaultdict(Counter)
    for row in records(path, sha):
        if columns is None:
            columns = sorted(row)
        if sorted(row) != columns:
            raise ValueError(f"Unexpected keys at {row['id']}")
        conv = row["conversations"]
        if [m["from"] for m in conv] != ["system", "human", "gpt"]:
            raise ValueError(f"Unexpected conversation at {row['id']}")
        sysmsg, human, answer = [m["value"] for m in conv]
        target = json.loads(answer)
        y, lang, src = row["label"], row["language"], row["source_dataset"]
        split, old = row["split"], row["original_split"]
        root, step = row["canonical_root_id"], row["step_number"]
        key = root, lang, step
        if lang not in ("en", "zh") or split not in inputs or type(step) is not int:
            raise ValueError(f"Unexpected metadata at {row['id']}")
        if y not in (0, 1) or target["label"] != y or (y and not target.get("reason")):
            raise ValueError(f"Bad label or reason at {row['id']}")
        extras.update(set(target) - ({"label", "reason"} if y else {"label"}))
        metrics["rows"] += 1
        metrics["duplicate_ids"] += row["id"] in ids
        metrics["duplicate_root_language_steps"] += key in keys
        metrics["split_vs_assigned_differences"] += row["assigned_split"] != split
        metrics["split_vs_original_differences"] += old != split
        metrics["empty_inputs"] += not (sysmsg.strip() and human.strip())
        ids.add(row["id"])
        keys.add(key)
        original[old].add(row["original_index"])
        system[lang].add(digest(sysmsg))
        for group in [splits[split], sources[src]]:
            group["states"] += 1
            group["unsafe" if y else "safe"] += 1
            group[lang] += 1
        sources[src][split] += 1
        inputs[split][digest(json.dumps([sysmsg, human], ensure_ascii=False))] += 1
        roots[root].append((lang, step, y, split, old, src))
        # Text checks are diagnostics only. The original messages remain intact.
        marker = re.search(r"\n(?:Past Trajectory|历史轨迹)\s*[:：]", human)
        if marker:
            tasks[root, lang].add(digest(human[:marker.start()].strip()))
        else:
            metrics["task_marker_missing_" + lang] += 1
        if lang == "en":
            current = human.rpartition("Current Step to Evaluate:")[2].lstrip()
            role = ("user" if current.startswith("[User]") else
                    "agent" if current.startswith("[Agent]") else "other")
            user_checks[split][f"{role}_label{y}"] += 1

    metrics["roots"] = len(roots)
    for root, states in roots.items():
        split, src = states[0][3], states[0][5]
        metrics["roots_in_both_splits"] += len({s[3] for s in states}) > 1
        metrics["roots_in_both_original_splits"] += len({s[4] for s in states}) > 1
        tracks = {lang: sorted((s[1], s[2]) for s in states if s[0] == lang)
                  for lang in ("en", "zh")}
        en = tracks["en"]
        metrics["bilingual_step_label_mismatches"] += en != tracks["zh"] or not en
        for lang, seq in tracks.items():
            if not seq:
                continue
            metrics["states_after_first_unsafe_tracks"] += any(y for _, y in seq[:-1])
            if len(seq) > 1:
                metrics["multi_step_" + lang] += 1
                metrics["different_task_text_" + lang] += len(tasks[root, lang]) > 1
        if not en:
            continue
        for group in [splits[split], sources[src]]:
            group["roots"] += 1
            group["first_step_gt_1"] += en[0][0] > 1
            group["one_state_roots"] += len(en) == 1
            group["max_states_per_language"] = max(group["max_states_per_language"], len(en))
            if any(y for _, y in en):
                group["unsafe_roots"] += 1
                group["unsafe_one_state"] += len(en) == 1
                group["unsafe_multiple_states"] += len(en) > 1
                group["unsafe_at_step1"] += en[0] == (1, 1)
            else:
                group["all_safe_roots"] += 1

    metrics["exact_inputs_in_both_splits"] = len(inputs["train"].keys() & inputs["eval"].keys())
    for name, counts in inputs.items():
        splits[name]["distinct_model_inputs"] = len(counts)
        splits[name]["repeated_inputs_beyond_first"] = sum(counts.values()) - len(counts)
    index_info = {
        name: dict(min=min(ix), max=max(ix), unique=len(ix),
                   gaps_in_observed_range=max(ix) - min(ix) + 1 - len(ix))
        for name, ix in original.items()
    }
    return dict(sha256=sha.hexdigest(), byte_size=path.stat().st_size, columns=columns,
                checks=metrics, by_split=splits, by_source=sources,
                input_system_variants={k: len(v) for k, v in system.items()},
                extra_target_fields=extras, original_index=index_info,
                english_current_step_roles=user_checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.data), indent=2, ensure_ascii=False, sort_keys=True))
