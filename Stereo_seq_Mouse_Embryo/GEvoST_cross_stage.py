"""
GEvoST: cross-stage alignment of mouse embryo slices (E13.5 vs E14.5).
"""
import argparse
import os
import sys
import warnings

import scanpy as sc
import torch
from matplotlib import pyplot as plt

# Root of the repository (one level up from this file)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from gevost_multi import run_multi_stage


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser(description='GEvoST Mouse Embryo cross-stage')
    parser.add_argument('--highly_genes', type=int,   default=3000)
    parser.add_argument('--in_feats',     type=int,   default=100)
    parser.add_argument('--hidden_dim',   type=int,   default=64)
    parser.add_argument('--dropout',      type=float, default=0.0)
    parser.add_argument('--epoch',        type=int,   default=1000)
    parser.add_argument('--alpha1',       type=float, default=0.1)
    parser.add_argument('--alpha3',       type=float, default=0.1)
    parser.add_argument('--lr_DyGETST',  type=float, default=0.001)
    parser.add_argument('--lr_wd',        type=float, default=0.0001)
    parser.add_argument('--lr_Decoder',   type=float, default=0.0001)
    parser.add_argument('--wd_patience',  type=int,   default=30)
    parser.add_argument('--anno_key',     type=str,   default='annotation')
    parser.add_argument('--k_neighbors',  type=int,   default=30)
    parser.add_argument('--temperature',  type=float, default=0.3)
    args = parser.parse_args()
    print(args)

    datatype  = 'Stereo'
    data_root = './data/Stereo_seq_Mouse_embryo/'
    save_root = './Mouse_Embryo_paired_cross_stage/'
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'Mouse_Embryo_paired_cross_stage_graph_cache')
    os.makedirs(save_root, exist_ok=True)

    adata_t0 = sc.read(data_root + 'E13.5_E1S1.MOSTA.h5ad')
    adata_t1 = sc.read(data_root + 'E14.5_E1S1.MOSTA.h5ad')

    adata_t0 = sc.pp.subsample(adata_t0, n_obs=30000, random_state=0, copy=True)
    adata_t1 = sc.pp.subsample(adata_t1, n_obs=40000, random_state=0, copy=True)

    adata_list = [adata_t0, adata_t1]
    proj_list  = ['E13.5_E1S1', 'E14.5_E1S1']

    for adata, name in zip(adata_list, proj_list):
        sc.pl.spatial(adata, img_key=None, color=['annotation'],
                      title=[name], spot_size=3, show=False)
        plt.axis('off')
        save_path = os.path.join(save_root, f'{name}.pdf')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.show()
        print(f'Saved: {save_path}')

    print('\nData loaded:')
    for name, adata in zip(proj_list, adata_list):
        print(f'  {name}: {adata.shape[0]} cells, {adata.shape[1]} genes')

    run_multi_stage(adata_list, proj_list, args, device, datatype,
                    save_root, anno_key=args.anno_key, cache_dir=cache_dir)
