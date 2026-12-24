"""Small file utilities. Never include the corpus in exception messages."""
import hashlib
import json
from pathlib import Path


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonlines(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path} line {number} is incomplete or invalid") from error


def model_files(folder):
    """Detect local replacement without hashing many GB of weights on every run."""
    return [[f.name, f.stat().st_size, f.stat().st_mtime_ns]
            for f in sorted(folder.iterdir()) if f.is_file()
            and f.suffix in {".json", ".bin", ".safetensors", ".jinja", ".txt"}]


def fingerprint(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()
