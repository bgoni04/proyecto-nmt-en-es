"""Modelo D: ajuste fino de un Transformer preentrenado (Helsinki-NLP/opus-mt-en-es).

El modelo preentrenado recibe texto crudo (con mayúsculas, acentos y puntuación), que es
lo que vio en su preentrenamiento. La normalización simétrica se aplica solo al calcular
BLEU (predicciones y referencias pasan por clean_text), igual que en los modelos A–C.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import make_loader


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def make_mt_collate(tokenizer, max_length=128):
    def collate(batch):
        src = [en for en, _ in batch]
        tgt = [es for _, es in batch]
        enc = tokenizer(src, text_target=tgt, max_length=max_length, truncation=True,
                        padding=True, return_tensors="pt")
        labels = enc["labels"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "labels": labels}
    return collate


def make_mt_loader(pairs, tokenizer, batch_size, shuffle, max_length=128, num_workers=2):
    lengths = [len(en.split()) + len(es.split()) for en, es in pairs]
    return make_loader(PairDataset(pairs), batch_size, shuffle,
                       collate_fn=make_mt_collate(tokenizer, max_length), lengths=lengths,
                       num_workers=num_workers)


def pretrained_batch_loss(model, batch, device):
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    if hasattr(model, "prepare_decoder_input_ids_from_labels"):
        dec_in = model.prepare_decoder_input_ids_from_labels(labels=labels)
        logits = model(input_ids=input_ids, attention_mask=attention_mask,
                       decoder_input_ids=dec_in).logits
    else:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).logits
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                               ignore_index=-100, reduction="sum")
    return loss_sum, (labels != -100).sum()


def build_pretrained_model(name, freeze_encoder=False, freeze_embeddings=False):
    """Carga el modelo y aplica congelamiento parcial.

    Nota (Marian): los embeddings están compartidos entre encoder, decoder y lm_head,
    así que congelar el encoder también congela esos embeddings.
    """
    from transformers import AutoModelForSeq2SeqLM
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    if freeze_embeddings:
        for p in model.get_input_embeddings().parameters():
            p.requires_grad = False
    if freeze_encoder:
        for p in model.get_encoder().parameters():
            p.requires_grad = False
    return model


def load_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def make_adamw(model, lr, weight_decay):
    """AdamW sin weight decay en bias y LayerNorm (práctica estándar)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)


def make_linear_warmup_scheduler(optimizer, train_loader, epochs, warmup_ratio):
    from transformers import get_linear_schedule_with_warmup
    total = len(train_loader) * epochs
    return get_linear_schedule_with_warmup(optimizer, int(warmup_ratio * total), total)
