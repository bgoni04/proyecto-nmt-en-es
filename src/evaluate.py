"""Inferencia, BLEU (global y por longitud), latencia, curvas y mapas de atención."""

import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import EOS_IDX, MAX_DECODE_LEN, MAX_SEQ_LEN
from .data import clean_text, pad_batch, tokenize


# ==========================================================================
# Traducción (decodificación greedy en todos los modelos, para comparar en igualdad)
# ==========================================================================
def _max_decode_len(n_src_tokens):
    return min(int(1.5 * n_src_tokens) + 10, MAX_DECODE_LEN, MAX_SEQ_LEN - 2)


@torch.no_grad()
def translate_scratch(model, sentences, src_vocab, tgt_vocab, device, kind, batch_size=64):
    """kind = 'lstm' (Modelo A) o 'transformer' (Modelos B/C). Devuelve lista de strings."""
    model.eval()
    preds = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(tokenize(sentences[i])))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        ids = [src_vocab.encode(sentences[i], add_eos=True, max_len=MAX_SEQ_LEN - 2) for i in idx]
        src = pad_batch(ids).to(device)
        max_len = _max_decode_len(max(len(x) for x in ids))
        if kind == "lstm":
            src_len = torch.tensor([len(x) for x in ids], dtype=torch.long)
            out, _ = model.greedy_decode(src, src_len, max_len=max_len)
        else:
            out = model.greedy_decode(src, max_len=max_len)
        for row, i in zip(out.tolist(), idx):
            preds[i] = tgt_vocab.decode(row)
    return preds


@torch.no_grad()
def translate_pretrained(model, tokenizer, sentences, device, batch_size=64, num_beams=1,
                         max_new_tokens=256):
    model.eval()
    preds = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i].split()))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([sentences[i] for i in idx], return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(device)
        out = model.generate(**enc, num_beams=num_beams, do_sample=False,
                             max_new_tokens=max_new_tokens)
        for text, i in zip(tokenizer.batch_decode(out, skip_special_tokens=True), idx):
            preds[i] = text
    return preds


# ==========================================================================
# BLEU con normalización simétrica
# ==========================================================================
def length_bucket(en):
    n = len(en.split())
    if 8 <= n <= 18:
        return "media"
    if n > 18:
        return "larga"
    return "corta"


def bleu_breakdown(predictions, pairs):
    """BLEU global, en oraciones medias (8–18 palabras) y largas (>18), según la longitud
    de la oración fuente en inglés. Predicciones Y referencias pasan por clean_text."""
    import sacrebleu
    hyps = [clean_text(p) for p in predictions]
    refs = [clean_text(es) for _, es in pairs]
    buckets = [length_bucket(en) for en, _ in pairs]

    def corpus(idx):
        if not idx:
            return float("nan")
        return sacrebleu.corpus_bleu([hyps[i] for i in idx], [[refs[i] for i in idx]]).score

    all_idx = list(range(len(pairs)))
    med = [i for i, b in enumerate(buckets) if b == "media"]
    lng = [i for i, b in enumerate(buckets) if b == "larga"]
    return {
        "bleu_global": corpus(all_idx),
        "bleu_media": corpus(med),
        "bleu_larga": corpus(lng),
        "chrf_global": sacrebleu.corpus_chrf(hyps, [refs]).score,
        "n_media": len(med),
        "n_larga": len(lng),
    }


# ==========================================================================
# Latencia de inferencia (ms por oración, batch = 1)
# ==========================================================================
def measure_latency(translate_one, sentences, device, n=100, warmup=5):
    for s in sentences[:warmup]:
        translate_one([s])
    times = []
    for s in sentences[:n]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        translate_one([s])
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


# ==========================================================================
# Caché de predicciones / métricas en Drive
# ==========================================================================
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cached(path, compute_fn):
    """Si el JSON existe en Drive lo carga; si no, lo calcula y lo guarda."""
    if os.path.exists(path):
        return load_json(path)
    value = compute_fn()
    save_json(value, path)
    return value


# ==========================================================================
# Gráficas
# ==========================================================================
def plot_learning_curves(histories, path=None, ncols=2):
    n = len(histories)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
    for ax, (name, h) in zip(axes.flat, histories.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], "o-", label="Train")
        ax.plot(ep, h["val_loss"], "s-", label="Validation")
        if "best_epoch" in h:
            b = int(h["best_epoch"]) + 1
            ax.axvline(b, ls="--", c="gray", alpha=0.7, label=f"Mejor val (época {b})")
        ax.set_title(name)
        ax.set_xlabel("Época")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_attention(attn, src_tokens, tgt_tokens, title, ax=None, path=None):
    """attn: matriz (T_out, S_in) con alpha_ij."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(0.5 * len(src_tokens) + 2, 0.45 * len(tgt_tokens) + 2))
    im = ax.imshow(attn, cmap="viridis", aspect="auto", vmin=0.0)
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=90)
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens)
    ax.set_xlabel("Entrada (inglés)")
    ax.set_ylabel("Salida generada (español)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")
        return fig


def _cut_at_eos(ids):
    ids = list(ids)
    return ids[:ids.index(EOS_IDX) + 1] if EOS_IDX in ids else ids


@torch.no_grad()
def lstm_attention(model, sentence, src_vocab, tgt_vocab, device):
    """Devuelve (alpha (T, S), src_tokens, tgt_tokens) para el Modelo A."""
    model.eval()
    ids = src_vocab.encode(sentence, add_eos=True)
    src = torch.tensor([ids], device=device)
    out, alphas = model.greedy_decode(src, torch.tensor([len(ids)]), _max_decode_len(len(ids)))
    out_ids = _cut_at_eos(out[0].tolist())
    attn = alphas[0, :len(out_ids), :].float().cpu().numpy()
    return attn, [src_vocab.itos[i] for i in ids], [tgt_vocab.itos[i] for i in out_ids]


@torch.no_grad()
def transformer_attention(model, sentence, src_vocab, tgt_vocab, device, layer=-1):
    """Devuelve (attn por cabeza (H, T, S), src_tokens, tgt_tokens) de la capa indicada."""
    model.eval()
    ids = src_vocab.encode(sentence, add_eos=True)
    src = torch.tensor([ids], device=device)
    out = model.greedy_decode(src, _max_decode_len(len(ids)))
    out_ids = _cut_at_eos(out[0].tolist())
    weights = model.cross_attention(src, torch.tensor([out_ids], device=device))
    attn = weights[layer][0].float().cpu().numpy()          # (H, T, S)
    return attn, [src_vocab.itos[i] for i in ids], [tgt_vocab.itos[i] for i in out_ids]
