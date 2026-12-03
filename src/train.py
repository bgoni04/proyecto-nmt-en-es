"""Bucle de entrenamiento genérico con checkpoint por época y reanudación automática."""

import math
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .config import PAD_IDX
from .persistence import (
    finalize_experiment, load_experiment, load_resume_checkpoint, save_experiment,
    save_resume_checkpoint,
)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def count_parameters(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def warmup_constant_scheduler(optimizer, warmup_steps):
    """LR lineal de 0 al valor base durante warmup_steps y luego constante."""
    def lr_lambda(step):
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup_steps)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _amp_context(device, use_amp):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# Funciones de pérdida por batch: devuelven (suma de CE sobre tokens reales, n_tokens)
# --------------------------------------------------------------------------
def lstm_batch_loss(model, batch, device, teacher_forcing_ratio=1.0):
    src = batch["src"].to(device, non_blocking=True)
    tgt = batch["tgt"].to(device, non_blocking=True)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    tf = teacher_forcing_ratio if model.training else 1.0
    logits = model(src, batch["src_len"], tgt_in, teacher_forcing_ratio=tf)
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt_out.reshape(-1),
                               ignore_index=PAD_IDX, reduction="sum")
    return loss_sum, (tgt_out != PAD_IDX).sum()


def transformer_batch_loss(model, batch, device):
    src = batch["src"].to(device, non_blocking=True)
    tgt = batch["tgt"].to(device, non_blocking=True)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    logits = model(src, tgt_in)
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt_out.reshape(-1),
                               ignore_index=PAD_IDX, reduction="sum")
    return loss_sum, (tgt_out != PAD_IDX).sum()


# --------------------------------------------------------------------------
# Una época (train o evaluación)
# --------------------------------------------------------------------------
def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, scaler=None,
              clip=1.0, use_amp=True):
    """Devuelve la Cross-Entropy promedio por token (ponderada por número de tokens)."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        with torch.set_grad_enabled(training):
            with _amp_context(device, use_amp):
                loss_sum, n_tokens = loss_fn(model, batch, device)
            loss = loss_sum / n_tokens.clamp(min=1)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
        total_loss += loss_sum.item()
        total_tokens += int(n_tokens.item())
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate_loss(model, loader, loss_fn, device, use_amp=True):
    loss = run_epoch(model, loader, loss_fn, device, use_amp=use_amp)
    return {"loss": loss, "perplexity": math.exp(min(loss, 50))}


# --------------------------------------------------------------------------
# Entrenamiento con reanudación
# --------------------------------------------------------------------------
def train_or_resume(model_name, model, optimizer, loss_fn, train_loader, val_loader, device,
                    save_dir, epochs, patience, scheduler=None, use_amp=True, clip=1.0):
    """Entrena guardando en Drive al final de cada época.

    - Si existe <model_name>_last.pt con finished=True: no entrena, solo carga los mejores pesos.
    - Si existe un checkpoint a medias: reanuda desde la época siguiente (mismo orden de batches).
    - Early stopping sobre val_loss (nunca sobre test). Al final devuelve el modelo con los
      pesos de la mejor época y el historial completo.
    """
    model.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    history = {"train_loss": [], "val_loss": [], "epoch_time_sec": [], "lr": []}
    start_epoch, best_val, bad_epochs = 0, float("inf"), 0

    ckpt = load_resume_checkpoint(model_name, save_dir, device)
    if ckpt is not None:
        if ckpt.get("finished"):
            print(f"[{model_name}] Entrenamiento ya terminado: cargando mejores pesos desde Drive.")
            return load_experiment(model, model_name, save_dir, device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        best_val, bad_epochs = ckpt["best_val"], ckpt["bad_epochs"]
        print(f"[{model_name}] Reanudando desde la época {start_epoch + 1} (mejor val_loss={best_val:.4f}).")
        del ckpt

    for epoch in range(start_epoch, epochs):
        if bad_epochs >= patience:
            break
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        _sync(device)
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler,
                               scaler, clip, use_amp)
        _sync(device)
        epoch_time = time.time() - t0
        val_loss = run_epoch(model, val_loader, loss_fn, device, use_amp=use_amp)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_time_sec"].append(epoch_time)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if val_loss < best_val - 1e-4:
            best_val, bad_epochs = val_loss, 0
            history["best_epoch"] = epoch
            save_experiment(model, None, history, model_name, save_dir)
            flag = "  <- mejor (guardado)"
        else:
            bad_epochs += 1
            flag = f"  (sin mejora {bad_epochs}/{patience})"
        history["stopped_early"] = bad_epochs >= patience

        save_resume_checkpoint(model_name, save_dir, model, optimizer, scheduler, scaler,
                               history, epoch, best_val, bad_epochs)
        print(f"[{model_name}] Época {epoch + 1:02d}/{epochs} | train {train_loss:.4f} | "
              f"val {val_loss:.4f} | ppl_val {math.exp(min(val_loss, 50)):.1f} | "
              f"{epoch_time:.0f}s{flag}")

    finalize_experiment(model_name, save_dir, history)
    return load_experiment(model, model_name, save_dir, device)


def diagnose_curves(history):
    """Resumen numérico para redactar el diagnóstico de convergencia / sobreajuste."""
    tr, va = history["train_loss"], history["val_loss"]
    best = int(history.get("best_epoch", min(range(len(va)), key=va.__getitem__)))
    after = va[best + 1:]
    return {
        "epocas_entrenadas": len(va),
        "mejor_epoca": best + 1,
        "val_loss_min": va[best],
        "train_loss_en_mejor": tr[best],
        "gap_final_val_menos_train": va[-1] - tr[-1],
        "aumento_val_tras_mejor": (max(after) - va[best]) if after else 0.0,
        "early_stopping": bool(history.get("stopped_early", False)),
        "seg_por_epoca_promedio": sum(history["epoch_time_sec"]) / len(history["epoch_time_sec"]),
    }
