import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import scanpy as sc
import ot
from sklearn import metrics
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def mclust_R(adata, num_cluster, modelNames='EEE',
             used_obsm='emb_pca', random_seed=2020):
    """\
    Clustering using the mclust algorithm (calls Rscript via subprocess).
    The parameters are the same as those in the R package mclust.
    """
    np.random.seed(random_seed)

    embedding = adata.obsm[used_obsm]

    tmp_dir  = tempfile.mkdtemp()
    data_csv = os.path.join(tmp_dir, 'emb.csv')
    out_csv  = os.path.join(tmp_dir, 'result.csv')

    np.savetxt(data_csv, embedding, delimiter=',')

    r_script = f"""\
library(mclust)
set.seed({random_seed})
data <- as.matrix(read.csv('{data_csv}', header=FALSE))
res  <- Mclust(data, G={num_cluster}, modelNames='{modelNames}')
write.csv(res$classification, '{out_csv}', row.names=FALSE)
"""
    r_file = os.path.join(tmp_dir, 'run_mclust.R')
    with open(r_file, 'w') as f:
        f.write(r_script)

    subprocess.run(['Rscript', r_file], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    mclust_res = pd.read_csv(out_csv)['x'].values.astype(int)

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int').astype('category')
    return adata


def clustering(adata, n_clusters=7, radius=50, embs='emb', is_pca=True,
               method='mclust', key_cluster='domain',
               start=0.1, end=3.0, increment=0.01, refinement=False):
    """\
    Spatial clustering based on the learned representation.

    Parameters
    ----------
    adata       : AnnData
    n_clusters  : int
    radius      : int       — neighbour count for label refinement
    embs        : str       — key in adata.obsm to cluster on
    is_pca      : bool      — apply PCA before clustering
    method      : str       — 'mclust', 'leiden', 'louvain', or 'kmeans'
    key_cluster : str       — adata.obs key to write cluster labels into
    refinement  : bool      — apply spatial refinement of labels
    """
    if is_pca:
        embedding = PCA(n_components=20, random_state=42).fit_transform(
            adata.obsm[embs].copy())
        adata.obsm['emb_pca'] = embedding
    else:
        embedding = adata.obsm[embs].copy()
        adata.obsm['emb_pca'] = embedding

    if method == 'mclust':
        adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
        adata.obs[key_cluster] = adata.obs['mclust']
    elif method == 'leiden':
        res = search_res(adata, n_clusters, use_rep='emb_pca',
                         method=method, start=start, end=end, increment=increment)
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs[key_cluster] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(adata, n_clusters, use_rep='emb_pca',
                         method=method, start=start, end=end, increment=increment)
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs[key_cluster] = adata.obs['louvain']
    elif method == 'kmeans':
        label_pred = KMeans(n_clusters=n_clusters, random_state=100).fit_predict(
            adata.obsm[embs])
        adata.obs[key_cluster] = pd.Categorical(label_pred.astype(str))

    if refinement:
        new_type = refine_label(adata, radius, key=key_cluster)
        adata.obs[key_cluster] = new_type


def refine_label(adata, radius=50, key='domain'):
    n_neigh  = radius
    old_type = adata.obs[key].values
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')
    n_cell   = distance.shape[0]

    new_type = []
    for i in range(n_cell):
        vec   = distance[i, :]
        index = vec.argsort()
        neigh_type = [old_type[index[j]] for j in range(1, n_neigh + 1)]
        new_type.append(max(neigh_type, key=neigh_type.count))

    return [str(t) for t in new_type]


def extract_top_value(map_matrix, retain_percent=0.1):
    top_k  = retain_percent * map_matrix.shape[1]
    return map_matrix * (
        np.argsort(np.argsort(map_matrix)) >= map_matrix.shape[1] - top_k)


def construct_cell_type_matrix(adata_sc):
    label     = 'cell_type'
    cell_type = sorted([str(s) for s in adata_sc.obs[label].unique()])
    mat = pd.DataFrame(
        np.zeros([adata_sc.n_obs, len(cell_type)]),
        index=adata_sc.obs_names, columns=cell_type)
    for cell in adata_sc.obs_names:
        mat.loc[cell, str(adata_sc.obs.loc[cell, label])] = 1
    return mat


def project_cell_to_spot(adata, adata_sc, retain_percent=0.1):
    map_matrix    = extract_top_value(adata.obsm['map_matrix'], retain_percent)
    matrix_cell_type = construct_cell_type_matrix(adata_sc).values
    matrix_proj   = map_matrix.dot(matrix_cell_type)

    cell_type = sorted([str(s) for s in adata_sc.obs['cell_type'].unique()])
    df_proj   = pd.DataFrame(matrix_proj, index=adata.obs_names, columns=cell_type)
    df_proj   = df_proj.div(df_proj.sum(axis=1), axis=0).fillna(0)
    adata.obs[df_proj.columns] = df_proj


def search_res(adata, n_clusters, method='leiden', use_rep='emb',
               start=0.1, end=3.0, increment=0.01):
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
            sc.tl.leiden(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
        elif method == 'louvain':
            sc.tl.louvain(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
        if count_unique == n_clusters:
            label = 1
            break

    assert label == 1, \
        "Resolution not found. Try a bigger range or smaller step."
    return res
