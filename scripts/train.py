from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.config import Aibys2Config, _load_simple_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Aibys2 text pretraining loop.")
    parser.add_argument("--config", default="configs/train_tiny.yaml")
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to resume from.")
    args = parser.parse_args()
    train_cfg = _load_simple_yaml(ROOT / args.config)

    try:
        import torch
        from torch.optim import AdamW

        from model.model import Aibys2Model
        from training.optimizer import cosine_lr
        from training.loss import mtp_loss
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise SystemExit("torch is not installed. Install requirements before running training.") from exc
        raise

    model_cfg = Aibys2Config.from_yaml(ROOT / train_cfg["model_config"])
    device = _resolve_device(train_cfg.get("device", "auto"), torch)
    train_tokens = _read_tokens(ROOT / train_cfg["train_bin"], torch)
    valid_tokens = _read_tokens(ROOT / train_cfg["valid_bin"], torch)
    model = Aibys2Model(model_cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"]))
    scaler = _make_scaler(train_cfg, torch, device)
    start_step = 0

    if args.resume:
        checkpoint = torch.load(
            ROOT / args.resume if not Path(args.resume).is_absolute() else args.resume,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint.get("step", 0))
        print(f"resumed from {args.resume} at step {start_step}")

    output_dir = ROOT / train_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    max_steps = int(train_cfg["max_steps"])
    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
    mtp_weight = float(train_cfg.get("mtp_weight", 0.0))
    for step in range(start_step + 1, max_steps + 1):
        lr = cosine_lr(step - 1, max_steps, int(train_cfg["warmup_steps"]), float(train_cfg["learning_rate"]))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(grad_accum_steps):
            batch = _sample_batch(train_tokens, int(train_cfg["batch_size"]), int(train_cfg["seq_len"]), torch, device)
            with _autocast(train_cfg, torch, device):
                outputs = model(batch, labels=batch, use_mtp=mtp_weight > 0)
                loss = outputs["loss"]
                if mtp_weight > 0 and outputs["mtp_logits"] is not None:
                    loss = loss + mtp_loss(outputs["mtp_logits"], batch, model.config.vocab_size, weight=mtp_weight)
                loss = loss / grad_accum_steps
            total_loss += float(loss.detach().cpu()) * grad_accum_steps
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step % int(train_cfg["log_every"]) == 0:
            print(f"step {step}/{max_steps} loss={total_loss / grad_accum_steps:.4f} lr={lr:.2e}")
        if step % int(train_cfg["eval_every"]) == 0:
            val_loss = _eval_loss(model, valid_tokens, train_cfg, torch, device)
            ppl = math.exp(min(val_loss, 20.0))
            print(f"eval step={step} loss={val_loss:.4f} ppl={ppl:.2f}")
        if step % int(train_cfg["save_every"]) == 0:
            ckpt = output_dir / f"step_{step}.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "config": model_cfg.__dict__,
                    "train_config": train_cfg,
                    "step": step,
                },
                ckpt,
            )
            print(f"saved {ckpt}")


def _resolve_device(name: str, torch):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _read_tokens(path: Path, torch):
    if not path.exists():
        raise SystemExit(f"missing tokenized data: {path}")
    data = path.read_bytes()
    tokens = torch.frombuffer(bytearray(data), dtype=torch.uint16).long()
    if tokens.numel() < 2:
        raise SystemExit(f"not enough tokens in {path}")
    return tokens


def _make_scaler(train_cfg, torch, device):
    amp_dtype = str(train_cfg.get("amp_dtype", "none")).lower()
    if device.type == "cuda" and amp_dtype == "fp16":
        return torch.cuda.amp.GradScaler()
    return None


def _autocast(train_cfg, torch, device):
    amp_dtype = str(train_cfg.get("amp_dtype", "none")).lower()
    if amp_dtype == "bf16" and device.type in {"cuda", "cpu"}:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    if amp_dtype == "fp16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return _NullContext()


def _sample_batch(tokens, batch_size: int, seq_len: int, torch, device):
    max_start = tokens.numel() - seq_len - 1
    if max_start <= 0:
        raise SystemExit("tokenized data is shorter than seq_len; lower seq_len or add more data")
    starts = torch.randint(0, max_start, (batch_size,))
    batch = torch.stack([tokens[start : start + seq_len] for start in starts])
    return batch.to(device)


def _eval_loss(model, tokens, train_cfg, torch, device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(int(train_cfg.get("eval_batches", 4))):
            batch = _sample_batch(tokens, int(train_cfg["batch_size"]), int(train_cfg["seq_len"]), torch, device)
            with _autocast(train_cfg, torch, device):
                outputs = model(batch, labels=batch)
            losses.append(float(outputs["loss"].detach().cpu()))
    model.train()
    return sum(losses) / len(losses)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    main()
