import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn import metrics
import scanpy as sc
import ot
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from typing import List, Mapping, Optional, Union
import faiss
import random
import torch
from anndata import AnnData
from sklearn.metrics.pairwise import euclidean_distances
from color import *
import plotly.graph_objects as go
from torch import Tensor
from sklearn.utils.extmath import randomized_svd
from pynvml import *


def get_free_gpu() -> int:
    nvmlInit()
    index = 0
    max_free = 0
    for i in range(torch.cuda.device_count()):
        h = nvmlDeviceGetHandleByIndex(i)
        info = nvmlDeviceGetMemoryInfo(h)
        if info.free > max_free:
            index = i
            max_free = info.free
    return index


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb_pca', random_seed=2020):
    """Clustering using the mclust algorithm (calls Rscript via subprocess)."""
    import tempfile, subprocess, os

    emb = adata.obsm[used_obsm].astype(np.float64)

    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
        input_path = f.name
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
        output_path = f.name
    with tempfile.NamedTemporaryFile(suffix='.R', delete=False, mode='w') as f:
        script_path = f.name
        f.write(f"""
library(mclust)
set.seed({random_seed})
data <- as.matrix(read.csv("{input_path}", header=FALSE))
res <- Mclust(data, G={num_cluster}, modelNames="{modelNames}")
write.csv(res$classification, "{output_path}", row.names=FALSE)
""")

    np.savetxt(input_path, emb, delimiter=',')
    result = subprocess.run(['Rscript', script_path], capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Rscript failed")

    labels = np.loadtxt(output_path, delimiter=',', skiprows=1).astype(int)
    os.unlink(input_path)
    os.unlink(output_path)
    os.unlink(script_path)

    adata.obs['mclust'] = labels
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata


def clustering(adata, n_clusters=7, radius=50, embs='emb', key_cluster='domain',
               method='mclust', start=0.1, end=3.0, increment=0.01,
               refinement=False, pca=True):
    """\
    Spatial clustering based on the learned representation.

    Parameters
    ----------
    adata : AnnData
    n_clusters : int
    radius : int, neighbors considered during refinement
    embs : str, key in adata.obsm to use as embedding
    key_cluster : str, key to store cluster labels in adata.obs
    method : 'mclust', 'leiden', 'louvain', or 'kmeans'
    refinement : bool, whether to apply spatial label refinement
    pca : bool, whether to run PCA before clustering
    """
    if pca:
        pca_obj = PCA(n_components=20, random_state=42)
        embedding = pca_obj.fit_transform(adata.obsm[embs].copy())
        adata.obsm['emb_pca'] = embedding

        if method == 'mclust':
            adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
            adata.obs[key_cluster] = adata.obs['mclust']
        elif method == 'leiden':
            res = search_res(adata, n_clusters, use_rep='emb_pca', method=method,
                             start=start, end=end, increment=increment)
            sc.tl.leiden(adata, random_state=0, resolution=res)
            adata.obs[key_cluster] = adata.obs['leiden']
        elif method == 'louvain':
            res = search_res(adata, n_clusters, use_rep='emb_pca', method=method,
                             start=start, end=end, increment=increment)
            sc.tl.louvain(adata, random_state=0, resolution=res)
            adata.obs[key_cluster] = adata.obs['louvain']
        elif method == 'kmeans':
            kmeans = KMeans(n_clusters=n_clusters, random_state=100)
            label_pred = kmeans.fit_predict(adata.obsm['emb_pca'])
            adata.obs['label_pred'] = label_pred.tolist()
            adata.obs[key_cluster] = adata.obs['label_pred'].astype('category')
    else:
        if method == 'mclust':
            adata = mclust_R(adata, used_obsm=embs, num_cluster=n_clusters)
            adata.obs[key_cluster] = adata.obs['mclust']
        elif method == 'leiden':
            res = search_res(adata, n_clusters, use_rep=embs, method=method,
                             start=start, end=end, increment=increment)
            sc.tl.leiden(adata, random_state=0, resolution=res)
            adata.obs[key_cluster] = adata.obs['leiden']
        elif method == 'louvain':
            res = search_res(adata, n_clusters, use_rep=embs, method=method,
                             start=start, end=end, increment=increment)
            sc.tl.louvain(adata, random_state=0, resolution=res)
            adata.obs[key_cluster] = adata.obs['louvain']
        elif method == 'kmeans':
            kmeans = KMeans(n_clusters=n_clusters, random_state=100)
            label_pred = kmeans.fit_predict(adata.obsm[embs])
            adata.obs['label_pred'] = label_pred.tolist()
            adata.obs[key_cluster] = adata.obs['label_pred'].astype('category')

    if refinement:
        new_type = refine_label(adata, radius, key=key_cluster)
        adata.obs[key_cluster] = new_type


def refine_label(adata, radius=50, key='label'):
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')
    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh + 1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    return [str(i) for i in new_type]


def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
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
    assert label == 1, "Resolution not found. Try a bigger range or smaller step."
    return res


def extract_top_value(map_matrix, retain_percent=0.1):
    top_k = retain_percent * map_matrix.shape[1]
    return map_matrix * (np.argsort(np.argsort(map_matrix)) >= map_matrix.shape[1] - top_k)


def construct_cell_type_matrix(adata_sc):
    label = 'cell_type'
    n_type = len(list(adata_sc.obs[label].unique()))
    zeros = np.zeros([adata_sc.n_obs, n_type])
    cell_type = sorted([str(s) for s in adata_sc.obs[label].unique()])
    mat = pd.DataFrame(zeros, index=adata_sc.obs_names, columns=cell_type)
    for cell in list(adata_sc.obs_names):
        ctype = adata_sc.obs.loc[cell, label]
        mat.loc[cell, str(ctype)] = 1
    return mat


def project_cell_to_spot(adata, adata_sc, retain_percent=0.1):
    map_matrix = extract_top_value(adata.obsm['map_matrix'])
    matrix_cell_type = construct_cell_type_matrix(adata_sc).values
    matrix_projection = map_matrix.dot(matrix_cell_type)
    cell_type = sorted([str(s) for s in adata_sc.obs['cell_type'].unique()])
    df_projection = pd.DataFrame(matrix_projection, index=adata.obs_names, columns=cell_type)
    df_projection = df_projection.div(df_projection.sum(axis=1), axis=0).fillna(0)
    adata.obs[df_projection.columns] = df_projection


def spatial_match(embds, reorder=True, smooth=True, smooth_range=20, scale_coord=True,
                  adatas=None, return_euclid=False, verbose=False, get_null_distri=False):
    r"""Match cells from different datasets based on cosine similarity using faiss."""
    if reorder and embds[0].shape[0] < embds[1].shape[0]:
        embd0 = embds[1]
        embd1 = embds[0]
        adatas = adatas[::-1] if adatas is not None else None
    else:
        embd0 = embds[0]
        embd1 = embds[1]

    if get_null_distri:
        e0 = torch.tensor(embd0)
        e1 = torch.tensor(embd1)
        s1 = torch.randint(0, e0.shape[0], (1000,))
        s2 = torch.randint(0, e1.shape[0], (1000,))
        cos = torch.nn.CosineSimilarity(dim=1)
        null_distri = cos(e0[s1], e1[s2])

    index = faiss.index_factory(embd1.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
    embd0_np = embd0.detach().cpu().numpy() if torch.is_tensor(embd0) else embd0
    embd1_np = embd1.detach().cpu().numpy() if torch.is_tensor(embd1) else embd1
    embd0_np = embd0_np.copy().astype('float32')
    embd1_np = embd1_np.copy().astype('float32')
    faiss.normalize_L2(embd0_np)
    faiss.normalize_L2(embd1_np)
    index.add(embd0_np)
    similarity, order = index.search(embd1_np, smooth_range)

    best = []
    if smooth and adatas is not None:
        if verbose:
            print('Smoothing mapping, make sure objects are in same direction')
        if scale_coord:
            adata1_coord = adatas[0].obsm['spatial'].copy()
            adata2_coord = adatas[1].obsm['spatial'].copy()
            for i in range(2):
                adata1_coord[:, i] = (adata1_coord[:, i] - np.min(adata1_coord[:, i])) / (
                    np.max(adata1_coord[:, i]) - np.min(adata1_coord[:, i]))
                adata2_coord[:, i] = (adata2_coord[:, i] - np.min(adata2_coord[:, i])) / (
                    np.max(adata2_coord[:, i]) - np.min(adata2_coord[:, i]))
        dis_list = []
        for query in range(embd1_np.shape[0]):
            ref_list = order[query, :smooth_range]
            dis = euclidean_distances(adata2_coord[query, :].reshape(1, -1),
                                      adata1_coord[ref_list, :])
            dis_list.append(dis)
            best.append(ref_list[np.argmin(dis)])
    else:
        best = order[:, 0]

    if return_euclid and smooth and adatas is not None:
        dis_array = np.squeeze(np.array(dis_list))
        if get_null_distri:
            return np.array(best), order, similarity, dis_array, null_distri
        else:
            return np.array(best), order, similarity, dis_array
    else:
        return np.array(best), order, similarity


def probabilistic_match(cos_cutoff: float = 0.6, euc_cutoff: int = 5, **kargs) -> List[List[int]]:
    best, index, similarity, eucli_array, null_distri = \
        spatial_match(**kargs, return_euclid=True, get_null_distri=True)
    null_distri = np.sort(null_distri)
    p_val = 1 - np.searchsorted(null_distri, similarity) / null_distri.shape[0]
    mask1 = p_val < 0.05
    sorted_indices = np.argpartition(eucli_array, euc_cutoff, axis=1)[:, :euc_cutoff]
    mask2 = np.full(eucli_array.shape, False, dtype=bool)
    mask2[np.arange(eucli_array.shape[0])[:, np.newaxis], sorted_indices] = True
    mask_mat = np.logical_and(mask1, mask2)
    filter_list = [row[mask].tolist() for row, mask in zip(index, mask_mat)]
    return [[i, j] for i, j in zip(np.arange(index.shape[0]), filter_list)]


def load_anndatas(adatas, feature='DPCA', dim=50, self_loop=False, join='inner',
                  backend='sklearn', singular=True, check_order=True, n_top_genes=2500):
    r"""Compute batch-corrected joint embeddings (DPCA) for two AnnData objects."""
    assert len(adatas) == 2
    assert feature.lower() in ['raw', 'hvg', 'pca', 'dpca', 'harmony', 'glue', 'scglue']
    if check_order and adatas[0].shape[0] < adatas[1].shape[0]:
        raise ValueError('Please change the order of adata1 and adata2 or set check_order=False')
    gpu_flag = torch.cuda.is_available()

    print(f'Using {feature} feature')
    adata_all = adatas[0].concatenate(adatas[1], join=join)
    sc.pp.highly_variable_genes(adata_all, n_top_genes=n_top_genes, flavor="seurat_v3")
    adata_all = adata_all[:, adata_all.var.highly_variable]
    sc.pp.normalize_total(adata_all)
    sc.pp.log1p(adata_all)
    adata_1 = adata_all[adata_all.obs['batch'] == '0']
    adata_2 = adata_all[adata_all.obs['batch'] == '1']
    sc.pp.scale(adata_1)
    sc.pp.scale(adata_2)

    if gpu_flag:
        print('Warning: Dual PCA is using GPU, which may cause OOM on large datasets.')
    Z_x, Z_y = dual_pca(adata_1.X, adata_2.X, dim=dim, singular=singular,
                         backend=backend, use_gpu=gpu_flag)
    return Z_x.numpy(), Z_y.numpy()


def dual_pca(X: np.ndarray, Y: np.ndarray,
             dim: Optional[int] = 50,
             singular: Optional[bool] = False,
             backend: Optional[str] = 'sklearn',
             use_gpu: Optional[bool] = True) -> List[Tensor]:
    r"""Dual PCA for batch correction between two expression matrices."""
    assert X.shape[1] == Y.shape[1]
    device = torch.device(f'cuda:{get_free_gpu()}' if torch.cuda.is_available() and use_gpu else 'cpu')
    X = torch.Tensor(X).to(device=device)
    Y = torch.Tensor(Y).to(device=device)
    cor_var = X @ Y.T
    if backend == 'torch':
        U, S, Vh = torch.linalg.svd(cor_var)
        if not singular:
            return U[:, :dim], Vh.T[:, :dim]
        Z_x = U[:, :dim] @ torch.sqrt(torch.diag(S[:dim]))
        Z_y = Vh.T[:, :dim] @ torch.sqrt(torch.diag(S[:dim]))
        return Z_x.cpu(), Z_y.cpu()
    elif backend == 'sklearn':
        cor_var = cor_var.cpu().numpy()
        U, S, Vh = randomized_svd(cor_var, n_components=dim, random_state=0)
        if not singular:
            return Tensor(U), Tensor(Vh.T)
        Z_x = U @ np.sqrt(np.diag(S))
        Z_y = Vh.T @ np.sqrt(np.diag(S))
        return Tensor(Z_x), Tensor(Z_y)


def get_color(n=1, cmap: str = 'scanpy', seed: int = 0):
    if cmap == 'scanpy' and n <= 10:
        step = 10 // n
        return vega_10_scanpy[::step][:n]
    elif cmap == 'scanpy' and n <= 20:
        step = 20 // n
        return vega_20_scanpy[::step][:n]
    elif cmap == 'scanpy' and n <= 28:
        step = 28 // n
        return zeileis_28[::step][:n]
    elif cmap == 'scanpy' and n <= 102:
        step = 102 // n
        return godsnot_102[::step][:n]
    else:
        print('WARNING: Using random color')
        random.seed(seed)
        if n == 1:
            return "#" + ''.join([random.choice('0123456789ABCDEF') for _ in range(6)])
        else:
            return ["#" + ''.join([random.choice('0123456789ABCDEF') for _ in range(6)]) for _ in range(n)]


def region_statistics(input, step: Optional[float] = 0.05, start: Optional[float] = 0.5,
                      number_of_interval: Optional[int] = 10) -> None:
    intervals = {'{:.3f}~{:.3f}'.format(step * x + start, step * (x + 1) + start): 0
                 for x in range(number_of_interval)}
    _interval_statistics(input, intervals)


def _interval_statistics(data, intervals: int) -> None:
    if len(data) == 0:
        return
    for num in data:
        for interval in intervals:
            lr = tuple(interval.split('~'))
            left, right = float(lr[0]), float(lr[1])
            if left <= num <= right:
                intervals[interval] += 1
    for key, value in intervals.items():
        print("%10s" % key, end='')
        print("%10s" % value, end='')
        print('%16s' % '{:.3%}'.format(value * 1.0 / len(data)))


class match_3D_multi():
    r"""Plot the cross-slice mapping result between 2 datasets in 3D."""

    def __init__(self, dataset_A: pd.DataFrame, dataset_B: pd.DataFrame,
                 matching: np.ndarray, meta: Optional[str] = None,
                 expr: Optional[str] = None, subsample_size: Optional[int] = 300,
                 reliability: Optional[np.ndarray] = None,
                 scale_coordinate: Optional[bool] = True,
                 rotate: Optional[List[str]] = None,
                 exchange_xy: Optional[bool] = False,
                 subset: Optional[List[int]] = None) -> None:
        self.dataset_A = dataset_A.copy()
        self.dataset_B = dataset_B.copy()
        self.meta = meta
        self.matching = matching
        self.conf = reliability
        self.subset = subset
        scale_coordinate = True if rotate is not None else scale_coordinate

        assert all(item in dataset_A.columns.values for item in ['index', 'x', 'y'])
        assert all(item in dataset_B.columns.values for item in ['index', 'x', 'y'])

        if meta:
            set1 = list(set(self.dataset_A[meta]))
            set2 = list(set(self.dataset_B[meta]))
            self.celltypes = sorted(set1 + [x for x in set2 if x not in set1])
            overlap = [x for x in set2 if x in set1]
            print(f"dataset1: {len(set1)} cell types; dataset2: {len(set2)} cell types; "
                  f"Total: {len(self.celltypes)}; Overlap: {len(overlap)}")
        self.expr = expr if expr else False

        if scale_coordinate:
            for i, dataset in enumerate([self.dataset_A, self.dataset_B]):
                for axis in ['x', 'y']:
                    dataset[axis] = (dataset[axis] - np.min(dataset[axis])) / (
                        np.max(dataset[axis]) - np.min(dataset[axis]))
                    if rotate is not None and axis in rotate[i]:
                        dataset[axis] = 1 - dataset[axis]
        if exchange_xy:
            self.dataset_B[['x', 'y']] = self.dataset_B[['y', 'x']]

        if subset is not None:
            matching = matching[:, subset]
        if matching.shape[1] > subsample_size and subsample_size > 0:
            self.matching = matching[:, np.random.choice(matching.shape[1], subsample_size, replace=False)]
        else:
            self.matching = matching
        print(f'Subsampled {self.matching.shape[1]} pairs from {matching.shape[1]}')
        self.datasets = [self.dataset_A, self.dataset_B]

    def draw_3D(self, size=[10, 10], conf_cutoff=0, point_size=[0.1, 0.1],
                line_width=0.3, line_color='grey', line_alpha=0.7,
                hide_axis=False, show_error=True, show_celltype=False,
                cmap='viridis', save=None):
        self.conf_cutoff = conf_cutoff
        show_error = show_error if self.meta else False
        fig = plt.figure(figsize=(size[0], size[1]))
        ax = fig.add_subplot(111, projection='3d')
        if self.meta:
            color = get_color(len(self.celltypes))
            c_map = {ct: color[i] for i, ct in enumerate(self.celltypes)}
            if self.expr:
                c_map = cmap
            for i, dataset in enumerate(self.datasets):
                if self.expr:
                    norm = plt.Normalize(dataset[self.expr].min(), dataset[self.expr].max())
                for cell_type in self.celltypes:
                    sl = dataset[dataset[self.meta] == cell_type]
                    if self.expr:
                        ax.scatter(sl['x'], sl['y'], i, s=point_size[i],
                                   c=sl[self.expr], cmap=c_map, norm=norm)
                    else:
                        ax.scatter(sl['x'], sl['y'], i, s=point_size[i], c=c_map[cell_type])
        else:
            for i, dataset in enumerate(self.datasets):
                ax.scatter(dataset['x'], dataset['y'], i, s=point_size[i])
        self.c_map = c_map
        self.draw_lines(ax, show_error, show_celltype, line_color, line_width, line_alpha)
        if hide_axis:
            plt.axis('off')
        if save is not None:
            plt.savefig(save)
        plt.show()

    def draw_lines(self, ax, show_error, show_celltype, line_color, line_width=0.3, line_alpha=0.7):
        for i in range(self.matching.shape[1]):
            if self.conf is not None and self.conf[i] < self.conf_cutoff:
                continue
            pair = self.matching[:, i]
            color = line_color
            if self.meta is not None:
                ct1 = self.dataset_A.loc[self.dataset_A['index'] == pair[1], self.meta].astype(str).values[0]
                ct2 = self.dataset_B.loc[self.dataset_B['index'] == pair[0], self.meta].astype(str).values[0]
                if show_error:
                    color = '#ade8f4' if ct1 == ct2 else '#ffafcc'
                if show_celltype:
                    color = self.c_map[ct1] if ct1 == ct2 else '#696969'
            point0 = np.append(self.dataset_A[self.dataset_A['index'] == pair[1]][['x', 'y']], 0)
            point1 = np.append(self.dataset_B[self.dataset_B['index'] == pair[0]][['x', 'y']], 1)
            coord = np.row_stack((point0, point1))
            ax.plot(coord[:, 0], coord[:, 1], coord[:, 2], color=color,
                    linestyle="dashed", linewidth=line_width, alpha=line_alpha)


class match_3D_celltype(match_3D_multi):
    r"""Highlight specific cell-type mappings in 3D visualization."""

    def __init__(self, dataset_A, dataset_B, matching, highlight_celltype=[[], []],
                 highlight_line='red', highlight_cell=None, meta=None, expr=None,
                 subsample_size=300, reliability=None, scale_coordinate=False,
                 rotate=None, exchange_xy=False) -> None:
        super().__init__(dataset_A, dataset_B, matching, meta, expr, subsample_size,
                         reliability, scale_coordinate, rotate, exchange_xy)
        print("Self celltypes:", self.celltypes)
        print("Highlight celltypes:", highlight_celltype[0])
        assert set(highlight_celltype[0]).issubset(set(self.celltypes))
        assert set(highlight_celltype[1]).issubset(set(self.celltypes))
        self.highlight_celltype = highlight_celltype
        self.highlight_line = highlight_line
        self.highlight_cell = highlight_cell

    def draw_lines(self, ax, show_error, show_celltype, default_color,
                   line_width=0.3, line_alpha=0.7):
        color_index = (self.highlight_celltype[0]
                       if len(self.highlight_celltype[0]) >= len(self.highlight_celltype[1])
                       else self.highlight_celltype[1])
        cmap = (self.highlight_line
                if isinstance(self.highlight_line, list) and len(self.highlight_line) >= len(color_index)
                else get_color(len(color_index)))
        for i in range(self.matching.shape[1]):
            pair = self.matching[:, i]
            a = self.dataset_A.loc[self.dataset_A['index'] == pair[1], self.meta].astype(str).values
            b = self.dataset_B.loc[self.dataset_B['index'] == pair[0], self.meta].astype(str).values
            if a not in self.highlight_celltype[0] or b not in self.highlight_celltype[1]:
                continue
            point0 = np.append(self.dataset_A[self.dataset_A['index'] == pair[1]][['x', 'y']], 0)
            point1 = np.append(self.dataset_B[self.dataset_B['index'] == pair[0]][['x', 'y']], 1)
            coord = np.row_stack((point0, point1))
            if self.highlight_cell:
                ax.scatter(point0[0], point0[1], point0[2], color=self.highlight_cell, alpha=1, s=1)
                ax.scatter(point1[0], point1[1], point1[2], color=self.highlight_cell, alpha=1, s=1)
            color = (cmap[color_index.index(a)]
                     if isinstance(cmap, list) and len(self.highlight_celltype[0]) >= len(self.highlight_celltype[1])
                     else cmap[color_index.index(b)] if isinstance(cmap, list) else cmap)
            color = color if show_error else self.highlight_line
            ax.plot(coord[:, 0], coord[:, 1], coord[:, 2], color=color,
                    linestyle="dashed", linewidth=line_width, alpha=line_alpha)


def Sankey(matching_table: pd.DataFrame, filter_num: Optional[int] = 50,
           color: Optional[List[str]] = 'red', title: Optional[str] = '',
           prefix: Optional[List[str]] = ['Stage44', 'Stage54'],
           layout: Optional[List[int]] = [1300, 900], font_size: Optional[float] = 15,
           font_color: Optional[str] = 'Black', save_name: Optional[str] = None,
           format: Optional[str] = 'png', width: Optional[int] = 1200,
           height: Optional[int] = 1000, return_fig: Optional[bool] = False) -> None:
    r"""Sankey diagram for cell-type mapping between two datasets."""
    source, target, value = [], [], []
    label_ref = [a + f'_{prefix[0]}' for a in matching_table.columns.to_list()]
    label_query = [a + f'_{prefix[1]}' for a in matching_table.index.to_list()]
    label_all = label_query + label_ref
    label2index = dict(zip(label_all, range(len(label_all))))

    for i, query in enumerate(label_query):
        for j, ref in enumerate(label_ref):
            if int(matching_table.iloc[i, j]) > filter_num:
                target.append(label2index[query])
                source.append(label2index[ref])
                value.append(int(matching_table.iloc[i, j]))

    fig = go.Figure(data=[go.Sankey(
        node=dict(pad=50, thickness=50, line=dict(color="green", width=0.5),
                  label=label_all, color=color),
        link=dict(source=source, target=target, value=value))],
        layout=go.Layout(autosize=False, width=layout[0], height=layout[1]))
    fig.update_layout(title_text=title, font_size=font_size, font_color=font_color)
    if save_name is not None:
        fig.write_image(save_name + f'.{format}', width=width, height=height)
    if return_fig:
        return fig


def multi_Sankey(matching_tables: List[pd.DataFrame], color: Optional[List[str]] = 'random',
                 title: Optional[str] = 'Sankey plot', layout: Optional[List[int]] = [1300, 900],
                 day: Optional[float] = 0, save_name: Optional[str] = None,
                 format: Optional[str] = 'svg') -> None:
    r"""Sankey diagram for cell-type mapping across multiple developmental stages."""
    mappings = len(matching_tables) + 1
    prefixes = [day + i for i in range(mappings)]
    source, target, value, label_set = [], [], [], set()
    for i, mt in enumerate(matching_tables):
        for lbl in ([a + f'_{prefixes[i]}' for a in mt.columns.to_list()] +
                    [a + f'_{prefixes[i+1]}' for a in mt.index.to_list()]):
            label_set.add(lbl)
    label2index = dict(zip(label_set, range(len(label_set))))

    for mt, prefix in zip(matching_tables, prefixes):
        for i, query in enumerate(mt.index):
            for j, ref in enumerate(mt.columns):
                if int(mt.iloc[i, j]) > 10:
                    target.append(label2index[query + '_' + str(prefix + 1)])
                    source.append(label2index[ref + '_' + str(prefix)])
                    value.append(int(mt.iloc[i, j]))

    if color == 'random':
        color = ([get_color()] * matching_tables[0].shape[0] +
                 [get_color() for _ in matching_tables for _ in range(matching_tables[0].shape[1])])

    fig = go.Figure(data=[go.Sankey(
        node=dict(pad=50, thickness=50, line=dict(color="green", width=0.5),
                  label=list(label_set), color=color),
        link=dict(source=source, target=target, value=value))],
        layout=go.Layout(autosize=False, width=layout[0], height=layout[1]))
    fig.update_layout(title_text=title,
                      font=dict(family="Times New Roman", size=25, color='Black', weight='bold'))
    if save_name is not None:
        fig.write_image(save_name + f'.{format}', width=layout[0], height=layout[1])
