"""
Multi-slice GEvoST model:  MvGCN encoder + TwoStepCrossSliceAttention.

Used by all multi-slice experiment scripts.
"""

import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


# ── low-level building blocks ──────────────────────────────────────────────

class WDiscriminator(nn.Module):
    """Wasserstein discriminator for cross-slice distribution alignment."""
    def __init__(self, hidden_size, hidden_size2=16):
        super().__init__()
        self.hidden  = nn.Linear(hidden_size, hidden_size2)
        self.hidden2 = nn.Linear(hidden_size2, hidden_size2)
        self.output  = nn.Linear(hidden_size2, 1)

    def forward(self, x):
        return self.output(
            F.leaky_relu(self.hidden2(
                F.leaky_relu(self.hidden(x), 0.2, inplace=True)
            ), 0.2, inplace=True))


class AvgReadout(nn.Module):
    def forward(self, emb, msk):
        if msk.is_sparse:
            vsum    = torch.sparse.mm(msk, emb)
            row_sum = torch.sparse.sum(msk, dim=1).to_dense().unsqueeze(1).clamp(min=1e-8)
        else:
            vsum    = torch.mm(msk, emb)
            row_sum = torch.sum(msk, 1, keepdim=True).clamp(min=1e-8)
        return F.normalize(vsum / row_sum, p=2, dim=1)


class Discriminator(nn.Module):
    def __init__(self, n_h):
        super().__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)
        for m in self.modules():
            if isinstance(m, nn.Bilinear):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x  = c.expand_as(h_pl)
        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)
        if s_bias1 is not None: sc_1 += s_bias1
        if s_bias2 is not None: sc_2 += s_bias2
        return torch.cat((sc_1, sc_2), 1)


# ── per-slice encoder ──────────────────────────────────────────────────────

class Encoder(nn.Module):
    """Dual-view GCN encoder (spatial graph + feature graph)."""
    def __init__(self, in_features, out_features, dropout, act):
        super().__init__()
        self.dropout = dropout
        self.act     = act

        self.weight1 = Parameter(torch.FloatTensor(in_features, out_features))
        self.weight2 = Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight1)
        nn.init.xavier_uniform_(self.weight2)

        self.disc = Discriminator(out_features)
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()

    def _gcn(self, feat, adj, weight):
        z = F.dropout(feat, self.dropout, self.training)
        z = torch.mm(z, weight)
        z = torch.spmm(adj, z) if adj.is_sparse else torch.mm(adj, z)
        return z, self.act(z)

    def forward(self, feat, feat_a, adj, adj_g, graph_neigh, graph_neigh_g):
        H_s,   emb_s   = self._gcn(feat,   adj, self.weight1)
        H_s_a, emb_s_a = self._gcn(feat_a, adj, self.weight1)
        g   = self.sigm(self.read(emb_s,   graph_neigh))
        g_a = self.sigm(self.read(emb_s_a, graph_neigh))
        ret_s   = self.disc(g,   emb_s,   emb_s_a)
        ret_s_a = self.disc(g_a, emb_s_a, emb_s)

        H_g,   emb_g   = self._gcn(feat,   adj_g, self.weight2)
        H_g_a, emb_g_a = self._gcn(feat_a, adj_g, self.weight2)
        g_g   = self.sigm(self.read(emb_g,   graph_neigh_g))
        g_g_a = self.sigm(self.read(emb_g_a, graph_neigh_g))
        ret_g   = self.disc(g_g,   emb_g,   emb_g_a)
        ret_g_a = self.disc(g_g_a, emb_g_a, emb_g)

        H_c = (H_s + H_g) / 2
        return H_c, H_s, H_g, ret_s, ret_s_a, ret_g, ret_g_a


# ── decoder ────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(self, hidden_dim, in_feats):
        super().__init__()
        self.w4 = Parameter(torch.Tensor(hidden_dim, in_feats))
        self.w5 = Parameter(torch.Tensor(hidden_dim, in_feats))
        nn.init.xavier_uniform_(self.w4)
        nn.init.xavier_uniform_(self.w5)

    def forward(self, emb, adj_g, adj_del):
        mm = torch.spmm if adj_g.is_sparse else torch.mm
        return 0.5 * (mm(adj_g,   torch.mm(emb, self.w4))
                    + mm(adj_del, torch.mm(emb, self.w5)))


# ── cross-slice attention ──────────────────────────────────────────────────

class TwoStepCrossSliceAttention(nn.Module):
    """
    Cross-slice sparse attention with dual-path (spatial + feature) KNN candidates.

    Step 1 : shared encoder projects each slice's joint embedding.
    Step 2 : joint KNN candidates from spatial-path and feature-path embeddings.
    Step 3 : Q/K/V projections.
    Step 4 : masked sparse attention (padding positions masked with -inf).
    Step 5 : residual + FFN refinement.
    """
    def __init__(self, d_model, k=20, dropout=0.1, temperature=0.3):
        super().__init__()
        self.k           = k
        self.scale       = d_model ** -0.5
        self.temperature = temperature

        self.shared_encoder = nn.Sequential(
            nn.Linear(d_model, d_model, bias=True),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )

        self.W_Q0 = nn.Linear(d_model, d_model, bias=False)
        self.W_K1 = nn.Linear(d_model, d_model, bias=False)
        self.W_V1 = nn.Linear(d_model, d_model, bias=False)
        self.W_Q1 = nn.Linear(d_model, d_model, bias=False)
        self.W_K0 = nn.Linear(d_model, d_model, bias=False)
        self.W_V0 = nn.Linear(d_model, d_model, bias=False)

        self.shared_out_proj  = nn.Linear(d_model, d_model, bias=False)
        self.shared_norm_attn = nn.LayerNorm(d_model)

        self.ffn0 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm0_ffn = nn.LayerNorm(d_model)
        self.norm1_ffn = nn.LayerNorm(d_model)

    def _faiss_search(self, src, tgt, k):
        device = src.device
        s = F.normalize(src.detach().cpu().float(), dim=1).numpy()
        t = F.normalize(tgt.detach().cpu().float(), dim=1).numpy()
        index = faiss.IndexFlatIP(s.shape[1])
        index.add(t)
        _, idx = index.search(s, min(k, len(t)))
        return torch.from_numpy(idx).long().to(device)

    def _union_idx(self, idx_a, idx_b):
        """Union the two sets of KNN candidates per query cell, return padded index + valid mask."""
        N      = idx_a.shape[0]
        device = idx_a.device
        combined = torch.cat([idx_a, idx_b], dim=1)   # (N, 2k)

        result = []
        for i in range(N):
            result.append(torch.unique(combined[i]))  # variable length per cell

        max_len    = max(r.shape[0] for r in result)
        padded     = torch.zeros(N, max_len, dtype=torch.long, device=device)
        valid_mask = torch.zeros(N, max_len, dtype=torch.bool, device=device)
        for i, r in enumerate(result):
            L = r.shape[0]
            padded[i, :L]     = r
            valid_mask[i, :L] = True
            if L < max_len:
                padded[i, L:] = r[-1]   # repeat-pad (will be masked out)

        return padded, valid_mask   # (N, k_union), (N, k_union)

    def _get_joint_knn_idx(self, H_s0, H_s1, H_g0, H_g1):
        idx_s_01 = self._faiss_search(H_s0, H_s1, self.k)
        idx_s_10 = self._faiss_search(H_s1, H_s0, self.k)
        idx_g_01 = self._faiss_search(H_g0, H_g1, self.k)
        idx_g_10 = self._faiss_search(H_g1, H_g0, self.k)
        idx_01, mask_01 = self._union_idx(idx_s_01, idx_g_01)
        idx_10, mask_10 = self._union_idx(idx_s_10, idx_g_10)
        return idx_01, mask_01, idx_10, mask_10

    def _sparse_attn(self, Q, K, V, knn_idx, valid_mask):
        K_s    = K[knn_idx]                                                      # (N, k_union, d)
        V_s    = V[knn_idx]
        scores = (Q.unsqueeze(1) * K_s).sum(-1) * self.scale / self.temperature # (N, k_union)
        scores = torch.where(valid_mask, scores, torch.full_like(scores, float('-inf')))
        weights = torch.softmax(scores, dim=-1)
        out     = (weights.unsqueeze(-1) * V_s).sum(1)                          # (N, d)
        return out, weights

    def forward(self, H_c0, H_c1, H_s0, H_s1, H_g0, H_g1):
        Z0 = H_c0 + self.shared_encoder(H_c0)
        Z1 = H_c1 + self.shared_encoder(H_c1)

        idx_01, mask_01, idx_10, mask_10 = self._get_joint_knn_idx(H_s0, H_s1, H_g0, H_g1)

        Q0, K1, V1 = self.W_Q0(Z0), self.W_K1(Z1), self.W_V1(Z1)
        Q1, K0, V0 = self.W_Q1(Z1), self.W_K0(Z0), self.W_V0(Z0)

        Z0_attn, A_01 = self._sparse_attn(Q0, K1, V1, idx_01, mask_01)
        Z1_attn, A_10 = self._sparse_attn(Q1, K0, V0, idx_10, mask_10)

        Z0_match = self.shared_norm_attn(Z0 + self.shared_out_proj(Z0_attn))
        Z1_match = self.shared_norm_attn(Z1 + self.shared_out_proj(Z1_attn))

        Z0_repr = self.norm0_ffn(Z0_match + self.ffn0(Z0_match))
        Z1_repr = self.norm1_ffn(Z1_match + self.ffn1(Z1_match))

        return Z0_match, Z1_match, Z0_repr, Z1_repr, A_01, idx_01, A_10, idx_10


# ── top-level model ────────────────────────────────────────────────────────

class GEvoST(nn.Module):
    """GEvoST multi-slice model: dual-view GCN + cross-slice attention."""

    def __init__(self, in_feats, hidden_dim, dropout, activation,
                 k_neighbors=20, temperature=0.3):
        super().__init__()
        self.MvGCN      = Encoder(in_feats, hidden_dim, dropout, activation)
        self.cross_attn = TwoStepCrossSliceAttention(
            d_model=hidden_dim, k=k_neighbors, dropout=0.1, temperature=temperature)

    def forward(self, node_feats_list, node_feats_a_list,
                adj_g_list, adj_del_list,
                graph_neigh_del_list, graph_neigh_g_list):

        H_c0, H_s0, H_g0, ret_s0, ret_sa0, ret_g0, ret_ga0 = self.MvGCN(
            node_feats_list[0], node_feats_a_list[0],
            adj_del_list[0], adj_g_list[0],
            graph_neigh_del_list[0], graph_neigh_g_list[0])

        H_c1, H_s1, H_g1, ret_s1, ret_sa1, ret_g1, ret_ga1 = self.MvGCN(
            node_feats_list[1], node_feats_a_list[1],
            adj_del_list[1], adj_g_list[1],
            graph_neigh_del_list[1], graph_neigh_g_list[1])

        (Z0_match, Z1_match,
         Z0_repr,  Z1_repr,
         A_01, idx_01, A_10, idx_10) = self.cross_attn(
            H_c0, H_c1, H_s0, H_s1, H_g0, H_g1)

        return (
            [Z0_match, Z1_match],           # emb_match  → WGAN alignment
            [Z0_repr,  Z1_repr],            # emb_repr   → decoder + clustering
            A_01, idx_01, A_10, idx_10,
            [H_s0, H_s1], [H_g0, H_g1],
            [H_c0, H_c1],                   # emb_cc     → H_c = (H_s+H_g)/2
            [ret_s0, ret_s1], [ret_g0, ret_g1],
            [ret_sa0, ret_sa1], [ret_ga0, ret_ga1]
        )
