"""Configuración central del proyecto (hiperparámetros, tokens especiales, rutas)."""

SEED = 23

# Tokens especiales (padding_idx = 0, obligatorio)
PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

# Vocabulario (construido SOLO con train_pairs)
MIN_FREQ = 2            # palabras con frecuencia < MIN_FREQ en train -> <unk>

# Longitudes
MAX_TRAIN_LEN = 128     # tokens máximos por lado al entrenar (el filtro deja <= 120 palabras)
MAX_SEQ_LEN = 256       # tamaño de la tabla posicional (1, MAX_SEQ_LEN, d_model)
MAX_DECODE_LEN = 200    # tope de pasos de decodificación en inferencia

BATCH_SIZE = 64

# Huella de auditoría obtenida con el spa.txt de ManyThings (versión del 13-feb-2026):
#   Train: 29130 | Val: 3641 | Test: 3642 | SHA-256 Test Audit ID: dbac04ac5648
# Si ManyThings publica otra versión del archivo, el hash cambiará: por eso el
# primer spa.txt descargado se cachea en Drive y se reutiliza en todas las sesiones.
EXPECTED_TEST_HASH = "dbac04ac5648"

# --------------------------------------------------------------------------
# Modelos entrenados desde cero
# --------------------------------------------------------------------------
MODEL_CONFIGS = {
    "A_bilstm_attn": dict(
        emb_dim=256, hid_dim=512, dropout=0.3,
        lr=1e-3, warmup_steps=0, epochs=20, patience=4,
        teacher_forcing_ratio=1.0, clip=1.0,
    ),
    "B_transformer_compacto": dict(
        d_model=128, num_heads=4, d_ff=512, num_layers=2, dropout=0.1,
        lr=5e-4, warmup_steps=1000, epochs=30, patience=5, clip=1.0,
    ),
    "C_transformer_base": dict(
        d_model=512, num_heads=8, d_ff=2048, num_layers=6, dropout=0.1,
        lr=1e-4, warmup_steps=1000, epochs=25, patience=5, clip=1.0,
    ),
}

# --------------------------------------------------------------------------
# Modelo D: Transfer Learning / Fine-Tuning
# --------------------------------------------------------------------------
PRETRAINED_NAME = "Helsinki-NLP/opus-mt-en-es"

D_CONFIGS = {
    # Ajuste fino completo con warmup lineal + weight decay
    "D1_full_lr5e-5_wd0.01": dict(
        lr=5e-5, weight_decay=0.01, warmup_ratio=0.1,
        freeze_encoder=False, freeze_embeddings=False,
        epochs=4, patience=2, batch_size=32, clip=1.0,
    ),
    # Congelamiento parcial: encoder + embeddings compartidos congelados,
    # solo se ajusta el decoder (lr más alto porque hay menos parámetros libres)
    "D2_frozen_enc_lr1e-4": dict(
        lr=1e-4, weight_decay=0.0, warmup_ratio=0.1,
        freeze_encoder=True, freeze_embeddings=True,
        epochs=4, patience=2, batch_size=32, clip=1.0,
    ),
}

USE_AMP = True  # mixed precision en GPU (acelera ~2x en T4)
