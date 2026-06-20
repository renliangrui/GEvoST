"""
Shared training helpers for GEvoST multi-slice experiments.
"""

import hashlib
import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import ceil
from scipy.sparse import save_npz, load_npz
from tqdm import tqdm

from preprocess import (add_contrastive_label, construct_delaunay,
                        features_construct_graph,
                        preprocess_adj_sparse)
from utils import load_anndatas
from model_multi import GEvoST, WDiscriminator, Decoder


def _to_sparse_tensor(mat, n=None):
    """Convert a scipy sparse matrix to a torch sparse COO tensor, optionally adding I_n."""
    if n is not None:
        mat = mat + sp.eye(n, format='csr')
    mat = sp.coo_matrix(mat)
    idx = torch.LongTensor(np.vstack([mat.row, mat.col]))
    val = torch.FloatTensor(mat.data)
    return torch.sparse_coo_tensor(idx, val, mat.shape)


# ── loss helpers ───────────────────────────────────────────────────────────

def feature_reconstruct_loss(embd, x, adj_g, adj_del, decoder):
    recon = decoder(embd, adj_g, adj_del)
    return recon, torch.norm(recon - x, dim=1, p=2).mean()


def train_gan(discriminator, optimizer_d, emb_match_list,
              batch_d_per_iter=5, anchor_scale=0.6):
    """One step of Wasserstein GAN training; returns generator loss."""
    embd0, embd1 = emb_match_list
    discriminator.train()
    anchor_size = ceil(embd1.size(0) * anchor_scale)

    for _ in range(batch_d_per_iter):
        w0 = discriminator(embd0)
        w1 = discriminator(embd1)
        a1 = w1.view(-1).argsort(descending=True)[:anchor_size]
        a0 = w0.view(-1).argsort(descending=False)[:anchor_size]
        optimizer_d.zero_grad()
        loss_d = (-torch.mean(discriminator(embd0[a0].clone().detach()))
                  + torch.mean(discriminator(embd1[a1].clone().detach())))
        loss_d.backward()
        optimizer_d.step()
        for p in discriminator.parameters():
            p.data.clamp_(-0.1, 0.1)

    w0 = discriminator(embd0)
    w1 = discriminator(embd1)
    a1 = w1.view(-1).argsort(descending=True)[:anchor_size]
    return -torch.mean(discriminator(embd1[a1]))


def train_reconstruct(decoders, optimizers, emb_repr_list,
                      features, adj_g_list, adj_del_list,
                      batch_r_per_iter=10):
    """Warm-up decoder training; returns (recon0, recon1, avg_loss)."""
    dec0, dec1 = decoders
    opt0, opt1 = optimizers
    e0, e1 = emb_repr_list
    ag0, ag1 = adj_g_list
    ad0, ad1 = adj_del_list

    dec0.train(); dec1.train()
    e0_c, e1_c = e0.clone().detach(), e1.clone().detach()
    for _ in range(batch_r_per_iter):
        opt0.zero_grad()
        _, loss = feature_reconstruct_loss(e0_c, features[0], ag0, ad0, dec0)
        loss.backward(); opt0.step()
    for _ in range(batch_r_per_iter):
        opt1.zero_grad()
        _, loss = feature_reconstruct_loss(e1_c, features[1], ag1, ad1, dec1)
        loss.backward(); opt1.step()

    rx0, l0 = feature_reconstruct_loss(e0, features[0], ag0, ad0, dec0)
    rx1, l1 = feature_reconstruct_loss(e1, features[1], ag1, ad1, dec1)
    return rx0, rx1, 0.5 * (l0 + l1)


# ── data preparation ───────────────────────────────────────────────────────

def _permutation(feature):
    return feature[np.random.permutation(np.arange(feature.shape[0]))]


def _build_or_load_dpca(adata_t0, adata_t1, args, cache_dir):
    """Compute (or load cached) DPCA embeddings for a pair of slices."""
    X0 = adata_t0.X.toarray() if hasattr(adata_t0.X, 'toarray') else np.array(adata_t0.X)
    X1 = adata_t1.X.toarray() if hasattr(adata_t1.X, 'toarray') else np.array(adata_t1.X)

    b0   = np.ascontiguousarray(X0.astype(np.float32)).tobytes()
    b1   = np.ascontiguousarray(X1.astype(np.float32)).tobytes()
    meta = f'in_feats={args.in_feats}_highly_genes={args.highly_genes}'.encode()
    key  = hashlib.md5(b0 + b1 + meta).hexdigest()[:16]

    path_t0 = os.path.join(cache_dir, f'{key}_dpca_t0.npy')
    path_t1 = os.path.join(cache_dir, f'{key}_dpca_t1.npy')

    if os.path.exists(path_t0) and os.path.exists(path_t1):
        print(f'  Loading DPCA from cache (key={key})...')
        z_x = np.load(path_t0)
        z_y = np.load(path_t1)
    else:
        print(f'  Computing DPCA (key={key})...')
        z_x, z_y = load_anndatas(
            [adata_t0, adata_t1], feature='DPCA',
            dim=args.in_feats, check_order=False,
            n_top_genes=args.highly_genes)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path_t0, z_x)
        np.save(path_t1, z_y)
        print(f'  DPCA cached (key={key})')

    adata_t0.obsm['X_dpca'] = z_x
    adata_t1.obsm['X_dpca'] = z_y


def _build_or_load_graph(adata, cache_dir):
    """Build (or load cached) spatial + feature graphs for one slice."""
    spatial_bytes = np.ascontiguousarray(adata.obsm['spatial'].astype(np.float32)).tobytes()
    feat_bytes    = np.ascontiguousarray(adata.obsm['feat'].astype(np.float32)).tobytes()
    key           = hashlib.md5(spatial_bytes + feat_bytes).hexdigest()[:12]

    keys  = ['adj', 'graph_neigh', 'adj_g', 'graph_neigh_g']
    paths = {k: os.path.join(cache_dir, f'{key}_{k}.npz') for k in keys}

    if all(os.path.exists(p) for p in paths.values()):
        print(f'  Loading graph from cache (key={key})...')
        for k, p in paths.items():
            adata.obsm[k] = load_npz(p)
    else:
        construct_delaunay(adata)
        features_construct_graph(adata)
        os.makedirs(cache_dir, exist_ok=True)
        for k, p in paths.items():
            save_npz(p, adata.obsm[k])
        print(f'  Graph cached (key={key})')


def prepare_pair(adata_t0, adata_t1, args, device, datatype, cache_dir):
    """Return a dict of tensors ready for model forward pass."""
    _build_or_load_dpca(adata_t0, adata_t1, args, cache_dir)

    for adata in [adata_t0, adata_t1]:
        feat = adata.obsm['X_dpca']
        adata.obsm['feat']   = feat
        adata.obsm['feat_a'] = _permutation(feat)

    for adata in [adata_t0, adata_t1]:
        add_contrastive_label(adata)
        _build_or_load_graph(adata, cache_dir)

    tensors = {k: [] for k in ['adj_g', 'adj_del', 'graph_neigh',
                                'graph_neigh_g', 'node_feats',
                                'node_feats_a', 'label_CSL']}
    for adata in [adata_t0, adata_t1]:
        adj_g   = preprocess_adj_sparse(adata.obsm['adj_g']).to(device)
        adj_del = preprocess_adj_sparse(adata.obsm['adj']).to(device)

        n = len(adata.obsm['spatial'])
        if datatype == 'CosMX':
            # CosMX needs sparse graph_neigh to handle large cell counts
            gn_del = _to_sparse_tensor(adata.obsm['graph_neigh'],   n).to(device)
            gn_g   = _to_sparse_tensor(adata.obsm['graph_neigh_g'], n).to(device)
        else:
            gn_del = torch.FloatTensor(adata.obsm['graph_neigh']   + np.eye(n)).to(device)
            gn_g   = torch.FloatTensor(adata.obsm['graph_neigh_g'] + np.eye(n)).to(device)

        tensors['adj_g'].append(adj_g)
        tensors['adj_del'].append(adj_del)
        tensors['graph_neigh'].append(gn_del)
        tensors['graph_neigh_g'].append(gn_g)
        tensors['node_feats'].append(torch.FloatTensor(adata.obsm['feat']).to(device))
        tensors['node_feats_a'].append(torch.FloatTensor(adata.obsm['feat_a']).to(device))
        tensors['label_CSL'].append(torch.FloatTensor(adata.obsm['label_CSL']).to(device))

    return tensors


# ── training loop ──────────────────────────────────────────────────────────

def train_one_pair(adata_t0, adata_t1, args, device, datatype,
                   save_root, pair_name, cache_dir):
    """Train GEvoST on a single slice pair and store embeddings into adata.obsm."""
    print(f'\n{"="*60}')
    print(f'  Training pair: {pair_name}')
    print(f'{"="*60}')

    tensors = prepare_pair(adata_t0, adata_t1, args, device, datatype, cache_dir)
    nf  = tensors['node_feats']
    nfa = tensors['node_feats_a']
    ag  = tensors['adj_g']
    ad  = tensors['adj_del']
    gn  = tensors['graph_neigh']
    gng = tensors['graph_neigh_g']
    csl = tensors['label_CSL']

    model = GEvoST(
        in_feats=args.in_feats, hidden_dim=args.hidden_dim,
        dropout=args.dropout, activation=nn.ReLU(),
        k_neighbors=args.k_neighbors,
        temperature=args.temperature).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_DyGETST)

    disc     = WDiscriminator(args.hidden_dim).to(device)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=args.lr_wd, weight_decay=5e-4)

    dec0 = Decoder(args.hidden_dim, args.in_feats).to(device)
    dec1 = Decoder(args.hidden_dim, args.in_feats).to(device)
    opt_dec0 = torch.optim.Adam(dec0.parameters(), lr=args.lr_Decoder, weight_decay=5e-4)
    opt_dec1 = torch.optim.Adam(dec1.parameters(), lr=args.lr_Decoder, weight_decay=5e-4)

    loss_CSL_fn = nn.BCEWithLogitsLoss()

    wd_ever_negative      = False
    wd_turned_positive_at = None
    early_stop_triggered  = False
    ckpt_prefix = os.path.join(save_root, f'ckpt_{pair_name}')

    feat_orig_t0 = torch.FloatTensor(adata_t0.obsm['X_dpca']).to(device)
    feat_orig_t1 = torch.FloatTensor(adata_t1.obsm['X_dpca']).to(device)

    print('  Begin training...')
    for epoch in tqdm(range(args.epoch)):
        model.train()
        optimizer.zero_grad()

        (emb_match, emb_repr,
         A_01, idx_01, A_10, idx_10,
         emb_s, emb_g, emb_cc,
         logits_s, logits_g,
         logits_sa, logits_ga) = model(nf, nfa, ag, ad, gn, gng)

        loss_wd = train_gan(disc, opt_disc, emb_match,
                            batch_d_per_iter=5, anchor_scale=0.6)
        _, _, loss_rec = train_reconstruct(
            [dec0, dec1], [opt_dec0, opt_dec1], emb_repr,
            [feat_orig_t0, feat_orig_t1], ag, ad, batch_r_per_iter=10)

        loss_csl = 0.5 * sum(
            loss_CSL_fn(logits_s[i],  csl[i]) +
            loss_CSL_fn(logits_sa[i], csl[i]) +
            loss_CSL_fn(logits_g[i],  csl[i]) +
            loss_CSL_fn(logits_ga[i], csl[i])
            for i in range(2))

        loss_total = loss_csl + args.alpha1 * loss_rec + args.alpha3 * loss_wd
        loss_total.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f'  Epoch [{epoch:>4}/{args.epoch}]  '
                  f'total={loss_total.item():.3f}  '
                  f'csl={loss_csl.item():.3f}  '
                  f'rec={loss_rec.item():.3f}  '
                  f'wd={loss_wd.item():.4f}')

        if loss_wd.item() < 0:
            wd_ever_negative = True
        if wd_ever_negative and loss_wd.item() > 0 and wd_turned_positive_at is None:
            wd_turned_positive_at = epoch
            print(f'\n  loss_wd > 0 at epoch {epoch}, saving checkpoint...')
            torch.save(model.state_dict(), ckpt_prefix + '_model.pth')
            torch.save(disc.state_dict(),  ckpt_prefix + '_disc.pth')
            torch.save(dec0.state_dict(),  ckpt_prefix + '_dec0.pth')
            torch.save(dec1.state_dict(),  ckpt_prefix + '_dec1.pth')
        if (wd_turned_positive_at is not None
                and epoch >= wd_turned_positive_at + args.wd_patience):
            print(f'\n  Early stopping at epoch {epoch}')
            early_stop_triggered = True
            break

    print('  Training finished!')
    if early_stop_triggered:
        print(f'  Loading checkpoint from epoch {wd_turned_positive_at}...')
        model.load_state_dict(torch.load(ckpt_prefix + '_model.pth'))
        dec0.load_state_dict(torch.load(ckpt_prefix + '_dec0.pth'))
        dec1.load_state_dict(torch.load(ckpt_prefix + '_dec1.pth'))

    model.eval(); dec0.eval(); dec1.eval()
    with torch.no_grad():
        (emb_match, emb_repr,
         A_01, idx_01, A_10, idx_10,
         emb_s, emb_g, emb_cc,
         _, _, _, _) = model(nf, nfa, ag, ad, gn, gng)

        rx0 = dec0(emb_repr[0], ag[0], ad[0])
        rx1 = dec1(emb_repr[1], ag[1], ad[1])

        to_np        = lambda t: F.normalize(t.cpu(), p=2, dim=1).detach().numpy()
        emb_match_np = [t.cpu().detach().numpy() for t in emb_match]
        emb_repr_np  = [t.cpu().detach().numpy() for t in emb_repr]
        emb_rec_np   = [to_np(rx0), to_np(rx1)]

        for i, (adata, emb_r, e_s, e_g, e_cc, e_match, e_repr) in enumerate(
                zip([adata_t0, adata_t1],
                    emb_rec_np,
                    [to_np(t) for t in emb_s],
                    [to_np(t) for t in emb_g],
                    [to_np(t) for t in emb_cc],
                    emb_match_np, emb_repr_np)):
            adata.obsm['emb']       = emb_r
            adata.obsm['emb_s']     = e_s
            adata.obsm['emb_g']     = e_g
            adata.obsm['emb_cc']    = e_cc
            adata.obsm['emb_match'] = e_match
            adata.obsm['emb_repr']  = e_repr
            for key in ['adj', 'adj_g', 'feat', 'feat_a', 'graph_neigh', 'graph_neigh_g']:
                adata.obsm.pop(key, None)

        adata_t0.obsm['transition_prob_fwd'] = A_01.detach().cpu().numpy()
        adata_t0.obsm['transition_idx_fwd']  = idx_01.detach().cpu().numpy()
        adata_t1.obsm['transition_prob_bwd'] = A_10.detach().cpu().numpy()
        adata_t1.obsm['transition_idx_bwd']  = idx_10.detach().cpu().numpy()

    return adata_t0, adata_t1, emb_match_np[0], emb_match_np[1]


def run_multi_stage(adata_list, proj_list, args, device, datatype,
                    save_root, anno_key, cache_dir):
    """Sequentially train GEvoST on all consecutive slice pairs."""
    assert len(adata_list) == len(proj_list) and len(adata_list) >= 2
    os.makedirs(save_root, exist_ok=True)

    for i in range(len(adata_list) - 1):
        t0_name   = proj_list[i]
        t1_name   = proj_list[i + 1]
        pair_name = f'{t0_name}_vs_{t1_name}'

        adata_list[i], adata_list[i + 1], _, _ = train_one_pair(
            adata_list[i], adata_list[i + 1],
            args, device, datatype, save_root, pair_name, cache_dir)

        adata_list[i].write(
            os.path.join(save_root, f'GEvoST_{pair_name}__{t0_name}.h5ad'))
        adata_list[i + 1].write(
            os.path.join(save_root, f'GEvoST_{pair_name}__{t1_name}.h5ad'))
