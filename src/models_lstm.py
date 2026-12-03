"""Modelo A: Encoder BiLSTM + Decoder LSTM autorregresivo con atención de Luong.

En cada paso i del decoder:
    score(h_i, he_j) = h_i^T (W_a he_j)          (producto punto tras proyectar el encoder)
    alpha_ij        = softmax_j(score)            (posiciones <pad> enmascaradas)
    c_i             = sum_j alpha_ij * he_j       (vector de contexto dinámico)
    h~_i            = tanh(W_c [h_i ; c_i])       (vector atencional, "input feeding")
    p(y_i)          = softmax(W_out h~_i)
"""

import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import EOS_IDX, PAD_IDX, SOS_IDX


class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        # "Puente": combina los estados finales forward/backward en el estado inicial del decoder
        self.bridge_h = nn.Linear(2 * hid_dim, hid_dim)
        self.bridge_c = nn.Linear(2 * hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_len):
        emb = self.dropout(self.embedding(src))                       # (B, S, E)
        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)                         # h, c: (2, B, H)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True,
                                         total_length=src.size(1))     # (B, S, 2H)
        h0 = torch.tanh(self.bridge_h(torch.cat([h[0], h[1]], dim=-1))).unsqueeze(0)
        c0 = torch.tanh(self.bridge_c(torch.cat([c[0], c[1]], dim=-1))).unsqueeze(0)
        return enc_out, (h0, c0)


class LuongAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim):
        super().__init__()
        self.W_a = nn.Linear(enc_dim, dec_dim, bias=False)

    def project_keys(self, enc_out):
        return self.W_a(enc_out)                                       # (B, S, H)

    def forward(self, query, keys, values, src_mask):
        # query (B, H) | keys (B, S, H) | values (B, S, 2H) | src_mask (B, S) True = token real
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2).float()  # (B, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)                          # alpha_ij
        context = torch.bmm(alpha.unsqueeze(1).to(values.dtype), values).squeeze(1)  # c_i
        return context, alpha


class AttnLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, enc_dim, dropout):
        super().__init__()
        self.hid_dim = hid_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim + hid_dim, hid_dim, batch_first=True)  # input feeding
        self.attention = LuongAttention(enc_dim, hid_dim)
        self.W_c = nn.Linear(hid_dim + enc_dim, hid_dim)
        self.out = nn.Linear(hid_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def step(self, y_prev, state, attn_vec_prev, keys, enc_out, src_mask):
        emb = self.dropout(self.embedding(y_prev))                      # (B, E)
        rnn_in = torch.cat([emb, attn_vec_prev.to(emb.dtype)], dim=-1).unsqueeze(1)
        out, state = self.lstm(rnn_in, state)
        h_t = out.squeeze(1)                                            # (B, H)
        context, alpha = self.attention(h_t, keys, enc_out, src_mask)
        attn_vec = torch.tanh(self.W_c(torch.cat([h_t, context.to(h_t.dtype)], dim=-1)))
        logits = self.out(self.dropout(attn_vec))                       # (B, V)
        return logits, state, attn_vec, alpha


class BiLSTMAttnSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim=256, hid_dim=512, dropout=0.3):
        super().__init__()
        self.encoder = BiLSTMEncoder(src_vocab_size, emb_dim, hid_dim, dropout)
        self.decoder = AttnLSTMDecoder(tgt_vocab_size, emb_dim, hid_dim, 2 * hid_dim, dropout)

    def _init_decoding(self, src, src_len):
        enc_out, state = self.encoder(src, src_len)
        src_mask = src != PAD_IDX
        keys = self.decoder.attention.project_keys(enc_out)
        attn_vec = enc_out.new_zeros(src.size(0), self.decoder.hid_dim)
        return enc_out, state, src_mask, keys, attn_vec

    def forward(self, src, src_len, tgt_in, teacher_forcing_ratio=1.0):
        """tgt_in = [<sos>, y1, ..., y_{T-1}] -> logits (B, T, V). Teacher forcing por defecto."""
        enc_out, state, src_mask, keys, attn_vec = self._init_decoding(src, src_len)
        y = tgt_in[:, 0]
        outputs = []
        T = tgt_in.size(1)
        for t in range(T):
            logits, state, attn_vec, _ = self.decoder.step(y, state, attn_vec, keys, enc_out, src_mask)
            outputs.append(logits)
            if t + 1 < T:
                use_tf = teacher_forcing_ratio >= 1.0 or random.random() < teacher_forcing_ratio
                y = tgt_in[:, t + 1] if use_tf else logits.argmax(-1)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src, src_len, max_len=100):
        """Devuelve (tokens (B, T), alphas (B, T, S)); la fila t de alphas generó el token t."""
        enc_out, state, src_mask, keys, attn_vec = self._init_decoding(src, src_len)
        B = src.size(0)
        y = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        tokens, alphas = [], []
        for _ in range(max_len):
            logits, state, attn_vec, alpha = self.decoder.step(y, state, attn_vec, keys, enc_out, src_mask)
            y = logits.argmax(-1).masked_fill(finished, PAD_IDX)
            tokens.append(y)
            alphas.append(alpha)
            finished |= y == EOS_IDX
            if finished.all():
                break
        return torch.stack(tokens, dim=1), torch.stack(alphas, dim=1)
