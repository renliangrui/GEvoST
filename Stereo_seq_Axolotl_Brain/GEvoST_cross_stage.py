"""
GEvoST: multi-stage developmental alignment of axolotl brain slices.
Stages: Stage44 → Stage54 → Stage57 → Juvenile → Adult → Metamorphosis
"""
import argparse
import os
import sys
import warnings

import scanpy as sc
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from gevost_multi import run_multi_stage


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser(description='GEvoST Axolotl Brain multi-stage')
    parser.add_argument('--highly_genes', type=int,   default=3000)
    parser.add_argument('--in_feats',     type=int,   default=100)
    parser.add_argument('--hidden_dim',   type=int,   default=64)
    parser.add_argument('--dropout',      type=float, default=0.0)
    parser.add_argument('--epoch',        type=int,   default=500)
    parser.add_argument('--alpha1',       type=float, default=0.1)
    parser.add_argument('--alpha3',       type=float, default=1.0)
    parser.add_argument('--lr_DyGETST',  type=float, default=0.001)
    parser.add_argument('--lr_wd',        type=float, default=0.0001)
    parser.add_argument('--lr_Decoder',   type=float, default=0.0001)
    parser.add_argument('--wd_patience',  type=int,   default=30)
    parser.add_argument('--anno_key',     type=str,   default='Annotation')
    parser.add_argument('--k_neighbors',  type=int,   default=20)
    parser.add_argument('--temperature',  type=float, default=0.3)
    args = parser.parse_args()
    print(args)

    datatype  = 'Stereo'
    data_root = './Axolotl_brain/development/data/'
    save_root = './Axolotl_multi_stage/'
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'Axolotl_Brain_development_multiple_graph_cache')

    adata_list = [
        sc.read(data_root + 'Stage44.h5ad'),
        sc.read(data_root + 'Stage54.h5ad'),
        sc.read(data_root + 'Stage57.h5ad'),
        sc.read(data_root + 'Juv.h5ad'),
        sc.read(data_root + 'Adult.h5ad'),
        sc.read(data_root + 'Meta.h5ad'),
    ]
    proj_list = ['Stage44', 'Stage54', 'Stage57', 'Juvenile', 'Adult', 'Metamorphosis']

    print('\nData loaded:')
    for name, adata in zip(proj_list, adata_list):
        print(f'  {name}: {adata.shape[0]} cells, {adata.shape[1]} genes')

    run_multi_stage(adata_list, proj_list, args, device, datatype,
                    save_root, anno_key=args.anno_key, cache_dir=cache_dir)
