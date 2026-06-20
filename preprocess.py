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
import harmonypy as hm


def get_feature_batch(adata):
    feat = adata.obsm['X_dpca']
    # data augmentation
    feat_a = permutation(feat)

    adata.obsm['feat'] = feat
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
    r"""
    Scanpy workflow using Seurat HVG

    Parameters
    ----------
    adata
        adata
    filter_cell
        whether to filter cells and genes
    min_gene
        min number of genes per cell
    min_cell
        min number of cells per gene
    call_hvg
        whether to call highly variable genes (only support seurat_v3 method)
    n_top_genes
        n top genes or gene list
    n_comps
        n PCA components
    viz
        whether to run visualize steps
    resolution
        resolution for leiden clustering (used when viz=True)

    Return
    ----------
    anndata object
    """
    if 'counts' not in adata.layers.keys():
        adata.layers["counts"] = adata.X.copy()

    if filter_cell:
        # sc.pp.filter_cells(adata, min_genes=min_gene)
        sc.pp.filter_genes(adata, min_cells=min_cell)

    if call_hvg:
        if isinstance(n_top_genes, int):
            if adata.n_vars > n_top_genes:
                print("Find the highly variable genes.")
                sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor="seurat_v3", batch_key=batch_key)
            else:
                adata.var['highly_variable'] = True
                print("All genes are highly variable.")
        elif isinstance(n_top_genes, list):
            adata.var['highly_variable'] = False
            n_top_genes = list(set(adata.var.index).intersection(set(n_top_genes)))
            adata.var.loc[n_top_genes, 'highly_variable'] = True
    else:
        print("Skip calling highly variable genes.")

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
    
        
def batch_correction(adata_t0, adata_t1, adata_t2, adata_t3, adata_t4, adata_t5, n_comps):
    adata_all = adata_t0.concatenate(adata_t1, adata_t2, adata_t3, adata_t4, adata_t5)
    adata_all = scanpy_workflow(adata_all, n_comps=n_comps)
    if n_comps > 0:
        harm = hm.run_harmony(adata_all.obsm['X_pca'], adata_all.obs, 'batch', max_iter_harmony=20)
    else:
        harm = hm.run_harmony(adata_all.X, adata_all.obs, 'batch', max_iter_harmony=20)
    Z = harm.Z_corr.T
    adata_all.obsm['X_harmony'] = Z
    # adata_t0.obsm['X_harmony'] = Z[:adata_t0.shape[0], :]
    # adata_t1.obsm['X_harmony'] = Z[adata_t1.shape[0]:, :]

    # 分别获取不同子数据集的观测值
    adata_t0.obsm['X_harmony'] = Z[:adata_t0.shape[0], :]
    adata_t1.obsm['X_harmony'] = Z[adata_t0.shape[0]: adata_t0.shape[0] + adata_t1.shape[0], :]
    adata_t2.obsm['X_harmony'] = Z[
                                 adata_t0.shape[0] + adata_t1.shape[0]: adata_t0.shape[0] + adata_t1.shape[0] +
                                                                        adata_t2.shape[0], :]
    # 继续依此类推，直到获取所有子数据集的观测值
    adata_t3.obsm['X_harmony'] = Z[
                                 adata_t0.shape[0] + adata_t1.shape[0] + adata_t2.shape[0]: adata_t0.shape[0] +
                                                                                            adata_t1.shape[0] +
                                                                                            adata_t2.shape[0] +
                                                                                            adata_t3.shape[0], :]
    adata_t4.obsm['X_harmony'] = Z[
                                 adata_t0.shape[0] + adata_t1.shape[0] + adata_t2.shape[0] + adata_t3.shape[0]:
                                 adata_t0.shape[0] +
                                 adata_t1.shape[0] +
                                 adata_t2.shape[0] +
                                 adata_t3.shape[0] +
                                 adata_t4.shape[0], :]
    adata_t5.obsm['X_harmony'] = Z[
                                 adata_t0.shape[0] + adata_t1.shape[0] + adata_t2.shape[0] + adata_t3.shape[0] +
                                 adata_t4.shape[0]:,
                                 :]

    adata_list = [adata_t0, adata_t1, adata_t2, adata_t3, adata_t4, adata_t5]

    return adata_list
    

def filter_with_overlap_gene(adata, adata_sc):
    # remove all-zero-valued genes
    #sc.pp.filter_genes(adata, min_cells=1)
    #sc.pp.filter_genes(adata_sc, min_cells=1)
    
    if 'highly_variable' not in adata.var.keys():
       raise ValueError("'highly_variable' are not existed in adata!")
    else:    
       adata = adata[:, adata.var['highly_variable']]
       
    if 'highly_variable' not in adata_sc.var.keys():
       raise ValueError("'highly_variable' are not existed in adata_sc!")
    else:    
       adata_sc = adata_sc[:, adata_sc.var['highly_variable']]   

    # Refine `marker_genes` so that they are shared by both adatas
    genes = list(set(adata.var.index) & set(adata_sc.var.index))
    genes.sort()
    print('Number of overlap genes:', len(genes))

    adata.uns["overlap_genes"] = genes
    adata_sc.uns["overlap_genes"] = genes
    
    adata = adata[:, genes]
    adata_sc = adata_sc[:, genes]
    
    return adata, adata_sc


def permutation(feature):
    # fix_seed(FLAGS.random_seed) 
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]
    
    return feature_permutated 


def dopca(data, dim=50):
    return PCA(n_components=dim).fit_transform(data)


def features_construct_graph(adata, k=3, pca=None, mode="connectivity", metric="cosine"):
    print("start features construct graph")
    features = adata.obsm['feat']
    if pca is not None:
        features = dopca(features, dim=pca)
    # print("k: ", k)
    # print("features_construct_graph features", features.shape)
    A = kneighbors_graph(features, k + 1, mode=mode, metric=metric, include_self=True)
    A = A.toarray()

    # row, col = np.diag_indices_from(A)
    # A[row, col] = 0
    # index = np.argwhere(A > 0)
    # np.savetxt('./result/fadj.csv', index, delimiter=',')

    fadj = A
    fadj = fadj + fadj.T
    fadj = np.where(fadj>1, 1, fadj)

    A = csr_matrix(A)
    adata.obsm['graph_neigh_g'] = A
    fadj = csr_matrix(fadj)
    adata.obsm['adj_g'] = fadj
    # return fadj, graph_neigh_g  #, nfadj


def construct_interaction(adata, n_neighbors=3):
    """Constructing spot-to-spot interactive graph"""
    position = adata.obsm['spatial']
    
    # calculate distance matrix
    distance_matrix = ot.dist(position, position, metric='euclidean')
    n_spot = distance_matrix.shape[0]
    
    adata.obsm['distance_matrix'] = distance_matrix
    
    # find k-nearest neighbors
    interaction = np.zeros([n_spot, n_spot])  
    for i in range(n_spot):
        vec = distance_matrix[i, :]
        distance = vec.argsort()
        for t in range(1, n_neighbors + 1):
            y = distance[t]
            interaction[i, y] = 1
         
    adata.obsm['graph_neigh'] = interaction
    
    # transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    
    adata.obsm['adj'] = adj


def construct_interaction_KNN(adata, n_neighbors=3):
    position = adata.obsm['spatial']
    n_spot = position.shape[0]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(position)  
    _ , indices = nbrs.kneighbors(position)
    x = indices[:, 0].repeat(n_neighbors)
    y = indices[:, 1:].flatten()
    interaction = np.zeros([n_spot, n_spot])
    interaction[x, y] = 1
    
    adata.obsm['graph_neigh'] = interaction
    
    # transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    
    adata.obsm['adj'] = adj
    print('Graph constructed!')


def construct_delaunay(adata):
    position = adata.obsm['spatial']
    tri = Delaunay(position)
    edges = tri.simplices
    interaction = np.zeros((len(position), len(position)))
    for i, j, k in edges:
        interaction[i][j] = 1
        interaction[j][k] = 1
        interaction[k][i] = 1

    # transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj > 1, 1, adj)

    interaction = csr_matrix(interaction)
    adata.obsm['graph_neigh'] = interaction
    adj = csr_matrix(adj)
    adata.obsm['adj'] = adj
    print('Graph constructed!')


def preprocess(adata):
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)


def get_feature(adata, deconvolution=False):
    if deconvolution:
       adata_Vars = adata
    else:   
       adata_Vars =  adata[:, adata.var['highly_variable']]
       
    if isinstance(adata_Vars.X, csc_matrix) or isinstance(adata_Vars.X, csr_matrix):
       feat = adata_Vars.X.toarray()[:, ]
    else:
       feat = adata_Vars.X[:, ] 
    
    # data augmentation
    feat_a = permutation(feat)
    
    adata.obsm['feat'] = feat
    adata.obsm['feat_a'] = feat_a    


def add_contrastive_label(adata):
    # contrastive label
    n_spot = adata.n_obs
    one_matrix = np.ones([n_spot, 1])
    zero_matrix = np.zeros([n_spot, 1])
    label_CSL = np.concatenate([one_matrix, zero_matrix], axis=1)
    adata.obsm['label_CSL'] = label_CSL


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    return adj.toarray()


def preprocess_adj(adj):
    """Preprocessing of adjacency matrix for simple GCN model and conversion to tuple representation."""
    adj_normalized = normalize_adj(adj)+np.eye(adj.shape[0])
    return adj_normalized 


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def normalize_sparse_matrix(mx):
    """Row-normalize sparse matrix"""
    from scipy.sparse import coo_matrix

    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    # mx = np.array(mx)
    mx = coo_matrix(mx)
    return mx


def preprocess_adj_sparse(adj):
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)    


def preprocess_adj_g(adj_g):
    adj_g = normalize_sparse_matrix(adj_g + sp.eye(adj_g.shape[0]))
    adj_g = sparse_mx_to_torch_sparse_tensor(adj_g)
    return adj_g


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


