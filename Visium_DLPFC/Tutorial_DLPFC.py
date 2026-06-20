import anndata
import numpy as np
import umap
from matplotlib import pyplot as plt
import warnings
import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
from utils import clustering
from DyGETST import gevost


def res_search_fixed_clus(adata, fixed_clus_count, increment=0.02):
    for res in sorted(list(np.arange(0.2, 2.5, increment)), reverse=True):
        sc.tl.leiden(adata, random_state=0, resolution=res)
        count_unique_leiden = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
        if count_unique_leiden == fixed_clus_count:
            break
    return res


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    data_root = '/path/to/DLPFC/'
    proj_list = ['151507', '151508', '151509', '151510',
                 '151669', '151670', '151671', '151672',
                 '151673', '151674', '151675', '151676']

    proj_idx  = 4
    alpha     = 100
    beta      = 10
    data_name = proj_list[proj_idx]
    save_root = f'./For_DLPFC/single/params_results/{data_name}/'
    os.makedirs(save_root, exist_ok=True)

    print(f'===== Project {proj_idx + 1} : {data_name}')
    file_fold = f'{data_root}/{data_name}'

    adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5',
                           load_images=True)
    adata.var_names_make_unique()

    Ann_df = pd.read_csv(f'{data_root}/{data_name}/metadata.tsv', sep='\t')
    adata.obs['Ground_Truth'] = Ann_df['layer_guess_reordered'].values
    adata = adata[~pd.isnull(adata.obs['Ground_Truth'])]

    model = gevost(adata, alpha=alpha, beta=beta, device=device)
    adata = model.train()

    n_clusters = 5 if data_name in ['151669', '151670', '151671', '151672'] else 7
    radius = 50
    tool   = 'mclust'

    if tool == 'mclust':
        clustering(adata, n_clusters, embs='emb', radius=radius,
                   method=tool, refinement=True)
    elif tool in ['leiden', 'louvain', 'kmeans']:
        clustering(adata, n_clusters, radius=radius, method=tool,
                   start=0.1, end=2.0, increment=0.01, refinement=True)

    ARI = metrics.adjusted_rand_score(adata.obs['domain'], adata.obs['Ground_Truth'])
    NMI = metrics.normalized_mutual_info_score(adata.obs['Ground_Truth'], adata.obs['domain'])
    print(f'=====NMI score = {NMI:.2f}; ARI score = {ARI:.2f}')

    sc.pl.spatial(adata, img_key='hires', color=['domain'],
                  title=[f'NMI={NMI:.2f} ARI={ARI:.2f}'], show=False)
    plt.axis('off')
    plt.show()
