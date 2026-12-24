"""Qwen2.5 LoRA SFT with LLaMA-Factory. Training only sees the train split."""
import fcntl
import math
import sys
import zipfile
from pathlib import Path

from .io import fingerprint, model_files, read_json, write_json
from .sft_data import fit_example, prepare_sft, verify_supervision


def make_config(model, out, *, device="cuda", dtype="bfloat16", cutoff=4096,
                batch=2, accumulation=16, epochs=3.0, lr=2e-4, steps=-1,
                seed=42, save_steps=500, flash=False, rank=16, alpha=32, dropout=0.1):
    if device not in ("cpu", "cuda") or dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("Invalid training device or dtype")
    if (min(batch, accumulation, epochs, lr, save_steps, rank, alpha) <= 0 or cutoff < 64
            or not math.isfinite(lr) or not math.isfinite(epochs) or not 0 <= dropout < 1
            or steps == 0 or steps < -1):
        raise ValueError("Invalid training limits")
    if device == "cpu" and (dtype != "float32" or flash):
        raise ValueError("For CPU testing use --dtype float32 without FlashAttention")
    return dict(
        model_name_or_path=str(model.resolve()), trust_remote_code=False,
        stage="sft", do_train=True, finetuning_type="lora", lora_target="all",
        lora_rank=rank, lora_alpha=alpha, lora_dropout=dropout,
        dataset="proact", dataset_dir=str((out / "dataset").resolve()), template="qwen",
        train_on_prompt=False, packing=False, cutoff_len=cutoff,
        preprocessing_num_workers=1, output_dir=str((out / "adapter").resolve()),
        per_device_train_batch_size=batch, gradient_accumulation_steps=accumulation,
        num_train_epochs=epochs, max_steps=steps, learning_rate=lr,
        optim="adamw_torch", lr_scheduler_type="cosine", warmup_ratio=0.0 if steps == 1 else 0.1,
        bf16=dtype == "bfloat16", fp16=dtype == "float16", use_cpu=device == "cpu",
        flash_attn="fa2" if flash else "sdpa", disable_gradient_checkpointing=False,
        logging_steps=min(10, save_steps), logging_first_step=True, logging_nan_inf_filter=False,
        save_steps=save_steps, save_only_model=False,
        save_total_limit=2, report_to="none", seed=seed, data_seed=seed,
        save_safetensors=True, overwrite_output_dir=False,
    )


def latest_checkpoint(directory, fp16=False):
    """Skip interrupted checkpoint writes, including truncated torch.save archives."""
    candidates = sorted(
        (int(p.name.split("-")[1]), p) for p in directory.glob("checkpoint-*")
        if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
    )
    archives = ["optimizer.pt", "scheduler.pt", "rng_state.pth"]
    if fp16:
        archives.append("scaler.pt")
    for step, path in reversed(candidates):
        try:
            state = read_json(path / "trainer_state.json")
            config = read_json(path / "adapter_config.json")
            if (step > 0 and state.get("global_step") == step
                    and config.get("peft_type") == "LORA"
                    and all(zipfile.is_zipfile(path / name) for name in archives)):
                from safetensors import SafetensorError, safe_open
                try:
                    with safe_open(str(path / "adapter_model.safetensors"), framework="pt",
                                   device="cpu") as tensors:
                        if any(".lora_B." in key for key in tensors.keys()):
                            return path
                except SafetensorError:
                    pass
        except (OSError, ValueError, AttributeError):
            pass
        print(f"Skipping incomplete checkpoint {path.name}", file=sys.stderr)
    if candidates:
        raise ValueError("No complete training checkpoint. Use a new output directory.")
    return None


def check_completed(adapter):
    """Validate a locally trained adapter both before reuse and before inference."""
    record = adapter.parent / "complete.json"
    if not record.is_file():
        raise ValueError("Training has not completed. Resume training before prediction.")
    result = read_json(record)
    if (result.get("updated") is not True
            or result.get("sha256") != fingerprint(adapter / "adapter_model.safetensors")
            or result.get("config_sha256") != fingerprint(adapter / "adapter_config.json")):
        raise ValueError("Saved adapter weights or configuration have changed")
    return result


def _finalize(adapter, config):
    import torch
    from safetensors import safe_open

    weights = adapter / "adapter_model.safetensors"
    params = read_json(adapter / "adapter_config.json")
    state = read_json(adapter / "trainer_state.json")
    loss = read_json(adapter / "train_results.json")["train_loss"]
    if (state["global_step"] <= 0 or state["global_step"] != state["max_steps"]
            or (config["max_steps"] > 0 and state["global_step"] != config["max_steps"])
            or not math.isfinite(loss)):
        raise RuntimeError("Training did not reach its target with a finite loss")
    if params.get("peft_type") != "LORA" or params.get("r") != config["lora_rank"]:
        raise RuntimeError("Saved adapter is inconsistent with the LoRA configuration")
    # Standard LoRA initializes B to zero. Reject a no-op or non-finite adapter.
    changed = 0
    with safe_open(str(weights), framework="pt", device="cpu") as tensors:
        for key in tensors.keys():
            tensor = tensors.get_tensor(key)
            if not torch.isfinite(tensor).all().item():
                raise RuntimeError(f"Non-finite adapter tensor: {key}")
            if ".lora_B." in key and torch.count_nonzero(tensor).item():
                changed += 1
    if not changed:
        raise RuntimeError("No LoRA B update detected. Check learning rate, steps and labels.")
    # Trainer's aggregate on resume need not include the preceding session's losses.
    last_loss = next((item["loss"] for item in reversed(state["log_history"])
                      if "loss" in item), None)
    if last_loss is not None and not math.isfinite(last_loss):
        raise RuntimeError("Non-finite logged training loss")
    result = dict(sha256=fingerprint(weights), updated=True, updated_b_matrices=changed,
                  config_sha256=fingerprint(adapter / "adapter_config.json"),
                  global_step=state["global_step"], trainer_reported_loss=loss,
                  last_logged_loss=last_loss)
    write_json(adapter.parent / "complete.json", result)
    return result


def _check_device(config):
    if config["use_cpu"]:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU via CUDA_VISIBLE_DEVICES for this single-GPU recipe")
    if config["bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16. Set --dtype float16.")


def train(data: Path, model: Path, out: Path, *, prepare_only=False, **params):
    config = make_config(model, out, **params)
    if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
        raise ValueError("Expected a local base model directory")
    context = read_json(model / "config.json").get("max_position_embeddings")
    if context and config["cutoff_len"] > context:
        raise ValueError("Training cutoff exceeds the base model context length")
    out.mkdir(parents=True, exist_ok=True)
    # Jobs share one output folder. POSIX releases this lock even after a crash.
    with (out / ".sft.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another SFT job holds {out}") from exc
        stats = prepare_sft(data, model, out / "dataset", config["cutoff_len"])
        summary = {k: v for k, v in stats.items() if k != "source"}
        print(f"Training data: {summary}", flush=True)
        record, adapter = out / "training.json", out / "adapter"
        spec = dict(train_sha256=stats["source"]["train_sha256"], sft_sha256=stats["sha256"],
                    base_files=stats["source"]["base_files"], config=config)
        if record.exists():
            if read_json(record) != spec:
                raise ValueError("Existing run uses different settings. Select a new output folder.")
        elif adapter.exists() or (out / "complete.json").exists():
            raise ValueError("Cannot reuse adapter directory without matching training.json")
        if prepare_only:
            checks = verify_supervision(out / "dataset", config)
            return dict(data=summary, supervision=checks, config=config)
        if (out / "complete.json").exists():
            check_completed(adapter)
            print("Using verified completed adapter", flush=True)
            return adapter

        _check_device(config)
        from llamafactory.train.tuner import run_exp

        checkpoint = latest_checkpoint(adapter, config["fp16"])
        args = dict(config)
        if checkpoint is not None:
            args["resume_from_checkpoint"] = str(checkpoint.resolve())
            print(f"Resuming from {checkpoint.name}", flush=True)
        if not record.exists():
            write_json(record, spec)
        run_exp(args=args)
        result = _finalize(adapter, config)
        print(f"Verified LoRA adapter: {result}", flush=True)
        return adapter
