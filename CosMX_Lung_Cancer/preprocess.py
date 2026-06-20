import os
import ot
import torch
import random
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData
from scipy.spatial import Delaunay
from torch.backends import cudnn
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from typing import List, Optional, Union


def get_feature_batch(adata):
    feat   = adata.obsm['X_dpca']
    feat_a = permutation(feat)
    adata.obsm['feat']   = feat
    adata.obsm['feat_a'] = feat_a


def scanpy_workflow(adata: AnnData,
                    filter_cell: Optional[bool] = True,
                    min_gene: Optional[int] = 200,
                    min_cell: Optional[int] = 5,
                    call_hvg: Optional[bool] = True,
                    n_top_genes: Optional[Union[int, List]] = 3000,
                    batch_key: Optional[str] = None,
                    n_comps: Optional[int] = 200,
                    viz: Optional[bool] = True,
                    resolution: Optional[float] = 0.8
                    ) -> AnnData:
    if 'counts' not in adata.layers.keys():
        adata.layers["counts"] = adata.X.copy()

    if filter_cell:
        sc.pp.filter_genes(adata, min_cells=min_cell)

    if call_hvg:
        if isinstance(n_top_genes, int):
            if adata.n_vars > n_top_genes:
                sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes,
                                            flavor="seurat_v3", batch_key=batch_key)
            else:
                adata.var['highly_variable'] = True
        elif isinstance(n_top_genes, list):
            adata.var['highly_variable'] = False
            n_top_genes = list(set(adata.var.index).intersection(set(n_top_genes)))
            adata.var.loc[n_top_genes, 'highly_variable'] = True

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, max_value=10)
    if n_comps > 0:
        sc.tl.pca(adata, n_comps=n_comps, svd_solver="arpack")

    if viz:
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_comps)
        sc.tl.umap(adata)
        sc.tl.leiden(adata, resolution=resolution)
    return adata


def construct_delaunay(adata, spatial_key='spatial', percentile=90):
    """
    Build a spatial adjacency graph via Delaunay triangulation with edge-length pruning.

    Produces sparse csr_matrix for both 'graph_neigh' (directed) and 'adj' (symmetric),
    compatible with CosMX's AvgReadout sparse path.
    """
    position = adata.obsm[spatial_key]
    n        = position.shape[0]

    tri       = Delaunay(position)
    triangles = tri.simplices

    edges = set()
    for i, j, k in triangles:
        edges.update([(min(i, j), max(i, j)),
                      (min(j, k), max(j, k)),
                      (min(k, i), max(k, i))])

    edge_list    = list(edges)
    edge_lengths = np.array([np.linalg.norm(position[i] - position[j])
                              for i, j in edge_list])
    length_threshold = np.percentile(edge_lengths, percentile)

    adj_matrix = np.zeros((n, n))
    for (i, j), dist in zip(edge_list, edge_lengths):
        if dist <= length_threshold:
            adj_matrix[i, j] = 1
            adj_matrix[j, i] = 1
    adj = csr_matrix(adj_matrix)

    graph_neigh_matrix = np.zeros((n, n))
    for i, j, k in triangles:
        if adj_matrix[i, j] == 1: graph_neigh_matrix[i, j] = 1
        if adj_matrix[j, k] == 1: graph_neigh_matrix[j, k] = 1
        if adj_matrix[k, i] == 1: graph_neigh_matrix[k, i] = 1

    zero_rows = (graph_neigh_matrix.sum(axis=1) == 0)
    if zero_rows.sum() > 0:
        for idx in np.where(zero_rows)[0]:
            graph_neigh_matrix[idx, idx] = 1

    adata.obsm['graph_neigh'] = csr_matrix(graph_neigh_matrix)
    adata.obsm['adj']         = adj


def features_construct_graph(adata, k=20, mode="connectivity", metric="cosine"):
    features = adata.obsm['X_dpca']
    A = kneighbors_graph(features, k + 1, mode=mode, metric=metric, include_self=True)
    A = A.toarray()

    fadj = A + A.T
    fadj = np.where(fadj > 1, 1, fadj)

    adata.obsm['graph_neigh_g'] = csr_matrix(A)
    adata.obsm['adj_g']         = csr_matrix(fadj)


def permutation(feature):
    ids = np.random.permutation(np.arange(feature.shape[0]))
    return feature[ids]


def add_contrastive_label(adata):
    n_spot    = adata.n_obs
    label_CSL = np.concatenate([np.ones([n_spot, 1]), np.zeros([n_spot, 1])], axis=1)
    adata.obsm['label_CSL'] = label_CSL


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices   = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values    = torch.from_numpy(sparse_mx.data)
    return torch.sparse.FloatTensor(indices, values, torch.Size(sparse_mx.shape))


def preprocess_adj_sparse(adj):
    adj   = sp.coo_matrix(adj)
    adj_  = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)


def preprocess_adj(adj):
    from scipy.sparse import coo_matrix
    adj   = sp.coo_matrix(adj)
    adj_  = (adj + sp.eye(adj.shape[0])).toarray()
    rowsum = adj_.sum(1, keepdims=True)
    rowsum[rowsum == 0] = 1
    return adj_ / rowsum


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark     = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
