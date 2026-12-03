"""Descarga, protocolo obligatorio de partición, normalización, vocabularios y DataLoaders."""

import json
import math
import os
import random
import re
import shutil
import hashlib
import unicodedata
import urllib.request
import warnings
import zipfile
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .config import (
    EOS_IDX, EXPECTED_TEST_HASH, MAX_TRAIN_LEN, MIN_FREQ, PAD_IDX, SEED, SOS_IDX,
    SPECIALS, UNK_IDX,
)

DATA_URL = "https://www.manythings.org/anki/spa-eng.zip"


# ==========================================================================
# 1. Descarga (con caché en Drive para que todas las sesiones usen el mismo archivo)
# ==========================================================================
def download_spa(data_dir="data", drive_cache=None):
    """Devuelve la ruta a spa.txt. Orden de búsqueda: data_dir -> caché en Drive -> descarga."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "spa.txt")
    if os.path.exists(path):
        return path

    cached = os.path.join(drive_cache, "spa.txt") if drive_cache else None
    if cached and os.path.exists(cached):
        shutil.copy(cached, path)
        print(f"spa.txt copiado desde la caché de Drive: {cached}")
        return path

    zip_path = os.path.join(data_dir, "spa-eng.zip")
    # ManyThings rechaza a veces el user-agent por defecto de Python
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
        f.write(resp.read())
    with zipfile.ZipFile(zip_path) as z:
        z.extract("spa.txt", data_dir)
    print(f"spa.txt descargado de {DATA_URL}")

    if drive_cache:
        shutil.copy(path, cached)
        print(f"Copia guardada en Drive: {cached}")
    return path


# ==========================================================================
# 2. Protocolo obligatorio (Sección 3 del enunciado) — NO MODIFICAR
# ==========================================================================
def load_and_split(path="spa.txt"):
    with open(path, "r", encoding="utf-8") as f:
        raw_pairs = [line.strip().split("\t")[:2] for line in f if "\t" in line]

    # Filtrado de complejidad mínima (>= 8 palabras en inglés, <= 120 tokens)
    filtered_pairs = [
        (en, es) for en, es in raw_pairs
        if 8 <= len(en.split()) <= 120 and len(es.split()) <= 120
    ]

    # Mezcla determinista con semilla fija (obligatoria para auditoría)
    rng = random.Random(23)
    rng.shuffle(filtered_pairs)

    # Partición estricta 80 % Train / 10 % Validation / 10 % Test
    n = len(filtered_pairs)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)

    train_pairs = filtered_pairs[:n_train]
    val_pairs = filtered_pairs[n_train:n_train + n_val]
    test_pairs = filtered_pairs[n_train + n_val:]

    # Huella de auditoría
    test_hash = hashlib.sha256("\n".join([p[0] for p in test_pairs]).encode()).hexdigest()[:12]
    return train_pairs, val_pairs, test_pairs, test_hash


def check_audit(train_pairs, val_pairs, test_pairs, test_hash, save_dir):
    """Imprime la auditoría, la guarda en Drive y verifica que no cambie entre sesiones."""
    audit = {
        "n_train": len(train_pairs), "n_val": len(val_pairs), "n_test": len(test_pairs),
        "test_hash": test_hash,
    }
    print(f"Train: {audit['n_train']} | Val: {audit['n_val']} | Test: {audit['n_test']}")
    print(f"SHA-256 Test Audit ID: {test_hash}")

    if test_hash != EXPECTED_TEST_HASH:
        warnings.warn(
            f"El hash ({test_hash}) difiere del registrado en config.py ({EXPECTED_TEST_HASH}). "
            "Probablemente es otra versión de spa.txt; repórtalo y usa siempre la misma copia."
        )

    path = os.path.join(save_dir, "audit.json")
    if os.path.exists(path):
        with open(path) as f:
            previous = json.load(f)
        if previous != audit:
            raise RuntimeError(
                f"La partición cambió respecto a la sesión anterior: {previous} vs {audit}. "
                "Borra data/spa.txt y vuelve a copiar el de Drive."
            )
    else:
        with open(path, "w") as f:
            json.dump(audit, f, indent=2)
    return audit


# ==========================================================================
# 3. Normalización (idéntica para entrenamiento y para BLEU)
# ==========================================================================
def clean_text(text):
    """Minúsculas, sin acentos (ñ -> n), sin signos de puntuación, espacios colapsados."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("'", "").replace("’", "")   # don't -> dont
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean_text(text).split()


# ==========================================================================
# 4. Vocabularios (SOLO a partir de train_pairs)
# ==========================================================================
class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        assert self.itos[:4] == SPECIALS

    @classmethod
    def build(cls, sentences, min_freq=MIN_FREQ):
        counter = Counter(tok for s in sentences for tok in tokenize(s))
        words = sorted((w for w, c in counter.items() if c >= min_freq),
                       key=lambda w: (-counter[w], w))
        return cls(SPECIALS + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, text, add_sos=False, add_eos=True, max_len=None):
        ids = [self.stoi.get(tok, UNK_IDX) for tok in tokenize(text)]
        if max_len is not None:
            ids = ids[:max_len]
        if add_sos:
            ids = [SOS_IDX] + ids
        if add_eos:
            ids = ids + [EOS_IDX]
        return ids

    def decode(self, ids):
        """Convierte ids a texto; se detiene en <eos> y omite <pad>/<sos>."""
        words = []
        for i in ids:
            i = int(i)
            if i == EOS_IDX:
                break
            if i in (PAD_IDX, SOS_IDX):
                continue
            words.append(self.itos[i])
        return " ".join(words)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def build_vocabs(train_pairs, min_freq=MIN_FREQ):
    eng_vocab = Vocab.build([en for en, _ in train_pairs], min_freq)
    spa_vocab = Vocab.build([es for _, es in train_pairs], min_freq)
    return eng_vocab, spa_vocab


def oov_rate(pairs, vocab, side):
    """Porcentaje de tokens que se mapean a <unk> (side=0 inglés, 1 español)."""
    total = unk = 0
    for pair in pairs:
        toks = tokenize(pair[side])
        total += len(toks)
        unk += sum(1 for t in toks if t not in vocab.stoi)
    return 100.0 * unk / max(total, 1)


# ==========================================================================
# 5. Datasets y DataLoaders con "bucketing" por longitud
# ==========================================================================
class TranslationDataset(Dataset):
    """Pares codificados: src = [w1..wn, <eos>], tgt = [<sos>, w1..wm, <eos>]."""

    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=MAX_TRAIN_LEN):
        self.examples = [
            (src_vocab.encode(en, add_eos=True, max_len=max_len),
             tgt_vocab.encode(es, add_sos=True, add_eos=True, max_len=max_len))
            for en, es in pairs
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def lengths(self):
        return [max(len(s), len(t)) for s, t in self.examples]


def pad_batch(seqs, pad_value=PAD_IDX):
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate_scratch(batch):
    src, tgt = zip(*batch)
    return {
        "src": pad_batch(src),
        "src_len": torch.tensor([len(s) for s in src], dtype=torch.long),  # en CPU (pack_padded)
        "tgt": pad_batch(tgt),
    }


class BucketBatchSampler(Sampler):
    """Agrupa ejemplos de longitud parecida (menos padding => épocas más rápidas).

    Determinista: el orden depende de seed + época (set_epoch), así que reanudar
    desde un checkpoint reproduce el mismo orden de batches.
    """

    def __init__(self, lengths, batch_size, shuffle=True, bucket_mult=50, seed=SEED):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_mult = bucket_mult
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
        chunk = self.batch_size * self.bucket_mult
        batches = []
        for i in range(0, len(idx), chunk):
            block = sorted(idx[i:i + chunk], key=lambda j: self.lengths[j])
            batches += [block[k:k + self.batch_size] for k in range(0, len(block), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        chunk = self.batch_size * self.bucket_mult
        n = len(self.lengths)
        return sum(math.ceil(min(chunk, n - i) / self.batch_size) for i in range(0, n, chunk))


def make_loader(dataset, batch_size, shuffle, collate_fn=collate_scratch, lengths=None,
                num_workers=2):
    lengths = lengths if lengths is not None else dataset.lengths()
    sampler = BucketBatchSampler(lengths, batch_size, shuffle=shuffle)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
