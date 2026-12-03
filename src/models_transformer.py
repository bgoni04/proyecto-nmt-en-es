"""Modelos B y C: Transformer Encoder–Decoder (Vaswani et al., 2017) con batch_first=True.

Las capas se implementan a mano sobre nn.MultiheadAttention para poder extraer los
pesos de cross-attention (alpha_ij) de cada cabeza y cada capa para los heatmaps.
"""

import math

import torch
import torch.nn as nn

from .config import EOS_IDX, MAX_SEQ_LEN, PAD_IDX, SOS_IDX


class PositionalEmbedding(nn.Module):
    """Embedding de tokens * sqrt(d_model) + codificación posicional sinusoidal.

    Corrección obligatoria de dimensiones: la matriz posicional tiene forma
    (1, max_seq_len, d_model) y se suma recortada a x.size(1) (dimensión temporal),
    compatible con tensores batch_first=True de forma (B, T).
    """

    def __init__(self, vocab_size, d_model, max_seq_len=MAX_SEQ_LEN, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))       # (1, max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                  # x: (B, T) ids
        T = x.size(1)
        if T > self.pe.size(1):
            raise ValueError(f"Secuencia de {T} tokens excede max_seq_len={self.pe.size(1)}")
        h = self.token_embedding(x) * math.sqrt(self.d_model)  # (B, T, d_model)
        h = h + self.pe[:, :T, :]                              # broadcast sobre el batch
        return self.dropout(h)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, src_pad_mask):
        a, _ = self.self_attn(x, x, x, key_padding_mask=src_pad_mask, need_weights=False)
        x = self.norm1(x + self.drop1(a))                  # Post-LN, como el artículo original
        x = self.norm2(x + self.drop2(self.ff(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, y, memory, causal_mask, tgt_pad_mask, src_pad_mask, need_weights=False):
        a, _ = self.self_attn(y, y, y, attn_mask=causal_mask, key_padding_mask=tgt_pad_mask,
                              need_weights=False)
        y = self.norm1(y + self.drop1(a))
        c, w = self.cross_attn(y, memory, memory, key_padding_mask=src_pad_mask,
                               need_weights=need_weights, average_attn_weights=False)
        y = self.norm2(y + self.drop2(c))
        y = self.norm3(y + self.drop3(self.ff(y)))
        return y, w                                        # w: (B, heads, T, S) o None


class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128, num_heads=4, d_ff=512,
                 num_layers=2, dropout=0.1, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.src_embed = PositionalEmbedding(src_vocab_size, d_model, max_seq_len, dropout)
        self.tgt_embed = PositionalEmbedding(tgt_vocab_size, d_model, max_seq_len, dropout)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._reset_parameters(d_model)

    def _reset_parameters(self, d_model):
        for name, p in self.named_parameters():
            if "token_embedding" in name:
                nn.init.normal_(p, mean=0.0, std=d_model ** -0.5)
                with torch.no_grad():
                    p[PAD_IDX].zero_()
            elif p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def causal_mask(T, device):
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

    def encode(self, src):
        src_pad_mask = src == PAD_IDX                      # True = posición de padding
        x = self.src_embed(src)
        for layer in self.encoder_layers:
            x = layer(x, src_pad_mask)
        return x, src_pad_mask

    def decode(self, tgt_in, memory, src_pad_mask, need_weights=False):
        T = tgt_in.size(1)
        causal = self.causal_mask(T, tgt_in.device)
        tgt_pad_mask = tgt_in == PAD_IDX
        y = self.tgt_embed(tgt_in)
        attn_weights = []
        for layer in self.decoder_layers:
            y, w = layer(y, memory, causal, tgt_pad_mask, src_pad_mask, need_weights)
            attn_weights.append(w)
        return self.generator(y), attn_weights

    def forward(self, src, tgt_in):
        memory, src_pad_mask = self.encode(src)
        logits, _ = self.decode(tgt_in, memory, src_pad_mask)
        return logits                                      # (B, T, V)

    @torch.no_grad()
    def greedy_decode(self, src, max_len=100):
        memory, src_pad_mask = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), SOS_IDX, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits, _ = self.decode(ys, memory, src_pad_mask)
            nxt = logits[:, -1].argmax(-1).masked_fill(finished, PAD_IDX)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == EOS_IDX
            if finished.all():
                break
        return ys[:, 1:]                                   # sin <sos>

    @torch.no_grad()
    def cross_attention(self, src, out_tokens):
        """Pesos de cross-attention para una traducción ya generada.

        out_tokens: (B, T) tokens generados (incluye <eos>). Se alimenta [<sos>, y1..y_{T-1}]
        para que la fila t corresponda al token de salida t. Devuelve lista por capa de
        tensores (B, heads, T, S).
        """
        memory, src_pad_mask = self.encode(src)
        sos = torch.full((out_tokens.size(0), 1), SOS_IDX, dtype=torch.long, device=src.device)
        tgt_in = torch.cat([sos, out_tokens[:, :-1]], dim=1)
        _, weights = self.decode(tgt_in, memory, src_pad_mask, need_weights=True)
        return weights
