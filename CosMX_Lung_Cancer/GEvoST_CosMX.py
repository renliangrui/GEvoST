"""
GEvoST: CosMX Lung Cancer cross-slice alignment (Lung5_Rep1 vs Lung5_Rep2).

Uses sparse Delaunay graph construction suited for the high cell-count CosMX data.
For the full analysis workflow (clustering, visualization, matching), see the
companion notebook: Tutorial_GEvoST_Lung5_1_Lung5_2.ipynb
"""
import argparse
import hashlib
import os
import sys
import warnings

import numpy as np
import scanpy as sc
import torch
import torch.nn as nn
from scipy.sparse import save_npz, load_npz
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(1, _ROOT)  # keep local dir (preprocess.py, utils.py) at index 0

from model_multi import GEvoST, WDiscriminator, Decoder
from gevost_multi import (feature_reconstruct_loss, train_gan, train_reconstruct,
                           _build_or_load_dpca, _to_sparse_tensor, _permutation)
from preprocess import (add_contrastive_label, construct_delaunay,
                        features_construct_graph, preprocess_adj_sparse)


# ---------------------------------------------------------------------------
# CosMX-specific graph building (sparse csr_matrix output)
# ---------------------------------------------------------------------------

def _build_graph(adata, cache_dir):
    spatial_bytes = np.ascontiguousarray(
        adata.obsm['spatial'].astype(np.float32)).tobytes()
    feat_bytes = np.ascontiguousarray(
        adata.obsm['feat'].astype(np.float32)).tobytes()
    cache_key  = hashlib.md5(spatial_bytes + feat_bytes).hexdigest()[:12]

    keys  = ['adj', 'graph_neigh', 'adj_g', 'graph_neigh_g']
    paths = {k: os.path.join(cache_dir, f'{cache_key}_{k}.npz') for k in keys}

    if all(os.path.exists(p) for p in paths.values()):
        print(f'  Loading graph from cache (key={cache_key})...')
        for k, p in paths.items():
            adata.obsm[k] = load_npz(p)
    else:
        construct_delaunay(adata)
        features_construct_graph(adata)
        os.makedirs(cache_dir, exist_ok=True)
        for k, p in paths.items():
            save_npz(p, adata.obsm[k])
        print(f'  Graph cached (key={cache_key})')


def prepare_pair(adata_t0, adata_t1, args, device, cache_dir):
    _build_or_load_dpca(adata_t0, adata_t1, args, cache_dir)

    for adata in [adata_t0, adata_t1]:
        feat = adata.obsm['X_dpca']
        adata.obsm['feat']   = feat
        adata.obsm['feat_a'] = _permutation(feat)

    [add_contrastive_label(a) for a in [adata_t0, adata_t1]]
    [_build_graph(a, cache_dir)    for a in [adata_t0, adata_t1]]

    tensors = {k: [] for k in ['adj_g', 'adj_del', 'graph_neigh',
                                'graph_neigh_g', 'node_feats',
                                'node_feats_a', 'label_CSL']}

    for adata in [adata_t0, adata_t1]:
        n       = adata.n_obs
        adj_g   = preprocess_adj_sparse(adata.obsm['adj_g']).to(device)
        adj_del = preprocess_adj_sparse(adata.obsm['adj']).to(device)
        gn_del  = _to_sparse_tensor(adata.obsm['graph_neigh'],   n).to(device)
        gn_g    = _to_sparse_tensor(adata.obsm['graph_neigh_g'], n).to(device)

        tensors['adj_g'].append(adj_g)
        tensors['adj_del'].append(adj_del)
        tensors['graph_neigh'].append(gn_del)
        tensors['graph_neigh_g'].append(gn_g)
        tensors['node_feats'].append(
            torch.FloatTensor(adata.obsm['feat']).to(device))
        tensors['node_feats_a'].append(
            torch.FloatTensor(adata.obsm['feat_a']).to(device))
        tensors['label_CSL'].append(
            torch.FloatTensor(adata.obsm['label_CSL']).to(device))

    return tensors


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_pair(adata_t0, adata_t1, args, device, save_root, pair_name, cache_dir):
    print(f'\n{"="*60}\n  Training pair: {pair_name}\n{"="*60}')

    tensors = prepare_pair(adata_t0, adata_t1, args, device, cache_dir)
    nf, nfa = tensors['node_feats'],  tensors['node_feats_a']
    ag, ad  = tensors['adj_g'],       tensors['adj_del']
    gn, gng = tensors['graph_neigh'], tensors['graph_neigh_g']
    csl     = tensors['label_CSL']

    model = GEvoST(
        in_feats=args.in_feats,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        activation=nn.ReLU(),
        k_neighbors=args.k_neighbors,
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_DyGETST)

    disc     = WDiscriminator(args.hidden_dim).to(device)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=args.lr_wd, weight_decay=5e-4)

    dec0 = Decoder(args.hidden_dim, args.in_feats).to(device)
    dec1 = Decoder(args.hidden_dim, args.in_feats).to(device)
    opt_dec0 = torch.optim.Adam(dec0.parameters(), lr=args.lr_Decoder, weight_decay=5e-4)
    opt_dec1 = torch.optim.Adam(dec1.parameters(), lr=args.lr_Decoder, weight_decay=5e-4)

    loss_CSL_fn = nn.BCEWithLogitsLoss()
    feat_t0 = torch.FloatTensor(adata_t0.obsm['X_dpca']).to(device)
    feat_t1 = torch.FloatTensor(adata_t1.obsm['X_dpca']).to(device)

    wd_ever_neg, wd_pos_at, stopped = False, None, False
    ckpt = os.path.join(save_root, f'ckpt_{pair_name}')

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
                            batch_d_per_iter=5, anchor_scale=0.8)

        _, _, loss_rec = train_reconstruct(
            [dec0, dec1], [opt_dec0, opt_dec1], emb_repr,
            [feat_t0, feat_t1], ag, ad, batch_r_per_iter=10)

        loss_csl = 0.5 * sum(
            loss_CSL_fn(logits_s[i], csl[i]) + loss_CSL_fn(logits_sa[i], csl[i]) +
            loss_CSL_fn(logits_g[i], csl[i]) + loss_CSL_fn(logits_ga[i], csl[i])
            for i in range(2))

        (loss_csl + args.alpha1 * loss_rec + args.alpha3 * loss_wd).backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f'  [{epoch:>4}/{args.epoch}] '
                  f'csl={loss_csl.item():.3f}  '
                  f'rec={loss_rec.item():.3f}  '
                  f'wd={loss_wd.item():.4f}')

        if loss_wd.item() < 0:
            wd_ever_neg = True
        if wd_ever_neg and loss_wd.item() > 0 and wd_pos_at is None:
            wd_pos_at = epoch
            torch.save(model.state_dict(), ckpt + '_model.pth')
            torch.save(dec0.state_dict(),  ckpt + '_dec0.pth')
            torch.save(dec1.state_dict(),  ckpt + '_dec1.pth')
        if wd_pos_at is not None and epoch >= wd_pos_at + args.wd_patience:
            print(f'\n  Early stopping at epoch {epoch}')
            stopped = True
            break

    print('  Training finished!')

    if stopped:
        model.load_state_dict(torch.load(ckpt + '_model.pth'))
        dec0.load_state_dict(torch.load(ckpt + '_dec0.pth'))
        dec1.load_state_dict(torch.load(ckpt + '_dec1.pth'))

    model.eval(); dec0.eval(); dec1.eval()
    with torch.no_grad():
        (emb_match, emb_repr,
         A_01, idx_01, A_10, idx_10,
         emb_s, emb_g, _,
         _, _, _, _) = model(nf, nfa, ag, ad, gn, gng)

        rx0 = dec0(emb_repr[0], ag[0], ad[0])
        rx1 = dec1(emb_repr[1], ag[1], ad[1])

        to_np = lambda t: nn.functional.normalize(t.cpu(), p=2, dim=1).detach().numpy()

        for adata, emb_r, e_s, e_g, e_match, e_repr in zip(
                [adata_t0, adata_t1],
                [to_np(rx0), to_np(rx1)],
                [to_np(emb_s[0]),    to_np(emb_s[1])],
                [to_np(emb_g[0]),    to_np(emb_g[1])],
                [t.cpu().numpy() for t in emb_match],
                [t.cpu().numpy() for t in emb_repr]):
            adata.obsm.update({
                'emb': emb_r, 'emb_s': e_s, 'emb_g': e_g,
                'emb_match': e_match, 'emb_repr': e_repr,
            })
            for k in ['adj', 'adj_g', 'feat', 'feat_a', 'graph_neigh', 'graph_neigh_g']:
                adata.obsm.pop(k, None)

        adata_t0.obsm['transition_prob_fwd'] = A_01.cpu().numpy()
        adata_t0.obsm['transition_idx_fwd']  = idx_01.cpu().numpy()
        adata_t1.obsm['transition_prob_bwd'] = A_10.cpu().numpy()
        adata_t1.obsm['transition_idx_bwd']  = idx_10.cpu().numpy()

    return adata_t0, adata_t1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser(description='GEvoST CosMX Lung Cancer')
    parser.add_argument('--highly_genes', type=int,   default=900)
    parser.add_argument('--in_feats',     type=int,   default=100)
    parser.add_argument('--hidden_dim',   type=int,   default=64)
    parser.add_argument('--dropout',      type=float, default=0.0)
    parser.add_argument('--epoch',        type=int,   default=600)
    parser.add_argument('--alpha1',       type=float, default=0.01)
    parser.add_argument('--alpha3',       type=float, default=0.1)
    parser.add_argument('--lr_DyGETST',   type=float, default=0.001)
    parser.add_argument('--lr_wd',        type=float, default=0.0001)
    parser.add_argument('--lr_Decoder',   type=float, default=0.0001)
    parser.add_argument('--wd_patience',  type=int,   default=10)
    parser.add_argument('--k_neighbors',  type=int,   default=20)
    parser.add_argument('--temperature',  type=float, default=0.3)
    parser.add_argument('--n_obs',        type=int,   default=60000,
                        help='cells to subsample per slice')
    args = parser.parse_args()
    print(args)

    data_root = './data/'
    save_root = './results/'
    cache_dir = os.path.join(save_root, 'graph_cache')
    os.makedirs(save_root, exist_ok=True)

    adata_t0 = sc.read(os.path.join(data_root, 'Lung5_Rep1.h5ad'))
    adata_t1 = sc.read(os.path.join(data_root, 'Lung5_Rep2.h5ad'))

    adata_t0 = sc.pp.subsample(adata_t0, n_obs=args.n_obs, random_state=0, copy=True)
    adata_t1 = sc.pp.subsample(adata_t1, n_obs=args.n_obs, random_state=0, copy=True)
    adata_t1 = adata_t1[adata_t1.obs['fov'] != 6].copy()

    print(f'\nData loaded:')
    print(f'  Lung5_Rep1: {adata_t0.shape[0]} cells, {adata_t0.shape[1]} genes')
    print(f'  Lung5_Rep2: {adata_t1.shape[0]} cells, {adata_t1.shape[1]} genes')

    pair_name = 'Lung5_Rep1_vs_Lung5_Rep2'
    adata_t0, adata_t1 = train_pair(
        adata_t0, adata_t1, args, device, save_root, pair_name, cache_dir)

    adata_t0.write(os.path.join(save_root, 'GEvoST_Lung5_Rep1.h5ad'))
    adata_t1.write(os.path.join(save_root, 'GEvoST_Lung5_Rep2.h5ad'))
    print(f'\nResults saved to: {save_root}')
