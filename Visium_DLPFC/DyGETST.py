import sklearn
import torch
from preprocess import (preprocess_adj, preprocess_adj_sparse, preprocess,
                        construct_delaunay, add_contrastive_label,
                        get_feature, permutation, fix_seed,
                        features_construct_graph)
import random
import scanpy as sc
import numpy as np
from model import Encoder
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd


class gevost():
    def __init__(self,
                 adata,
                 device=torch.device('cuda'),
                 learning_rate=0.001,
                 weight_decay=0.00,
                 epochs=600,
                 dim_output=64,
                 random_seed=41,
                 alpha=0.001,
                 beta=0.001,
                 datatype='10X',
                 save_reconstruct='False',
                 load_para=False
                 ):
        '''\
        Parameters
        ----------
        adata : anndata
            AnnData object of spatial data.
        device : string, optional
            Using GPU or CPU? The default is 'cpu'.
        learning_rate : float, optional
            Learning rate for ST representation learning. The default is 0.001.
        weight_decay : float, optional
            Weight factor to control the influence of weight parameters. The default is 0.00.
        epochs : int, optional
            Epoch for model training. The default is 600.
        dim_output : int, optional
            Dimension of output representation. The default is 64.
        random_seed : int, optional
            Random seed to fix model initialization. The default is 41.
        alpha : float, optional
            Weight factor to control the influence of reconstruction loss. The default is 0.001.
        beta : float, optional
            Weight factor to control the influence of contrastive loss. The default is 0.001.
        datatype : string, optional
            Data type of input. Supports '10X', 'Stereo', 'Slide'.
        save_reconstruct : string, optional
            Used for denoising or imputation task. The default is False.
        '''
        self.adata           = adata.copy()
        self.device          = device
        self.learning_rate   = learning_rate
        self.weight_decay    = weight_decay
        self.epochs          = epochs
        self.random_seed     = random_seed
        self.alpha           = alpha
        self.beta            = beta
        self.datatype        = datatype
        self.save_reconstruct = save_reconstruct
        self.load_para       = load_para

        fix_seed(self.random_seed)

        if self.save_reconstruct == 'True':
            sc.pp.calculate_qc_metrics(self.adata, inplace=True)
            self.adata = self.adata[:, self.adata.var['total_counts'] > 100]
            sc.pp.normalize_total(self.adata, target_sum=1e4)
            sc.pp.log1p(self.adata)
            self.adata_Vars = self.adata
            if isinstance(self.adata_Vars.X, csc_matrix) or isinstance(self.adata_Vars.X, csr_matrix):
                feat = self.adata_Vars.X.toarray()[:, ]
            else:
                feat = self.adata_Vars.X[:, ]
            feat_a = permutation(feat)
            self.adata.obsm['feat']   = feat
            self.adata.obsm['feat_a'] = feat_a
        else:
            if 'highly_variable' not in self.adata.var.keys():
                preprocess(self.adata)
            if 'feat' not in adata.obsm.keys():
                get_feature(self.adata)

        if 'adj' not in adata.obsm.keys():
            construct_delaunay(self.adata)

        if 'adj_g' not in adata.obsm.keys():
            features_construct_graph(self.adata)

        if 'label_CSL' not in adata.obsm.keys():
            add_contrastive_label(self.adata)

        self.features   = torch.FloatTensor(self.adata.obsm['feat'].copy()).to(self.device)
        self.features_a = torch.FloatTensor(self.adata.obsm['feat_a'].copy()).to(self.device)
        self.label_CSL  = torch.FloatTensor(self.adata.obsm['label_CSL']).to(self.device)
        self.adj        = self.adata.obsm['adj']

        self.graph_neigh = torch.FloatTensor(
            self.adata.obsm['graph_neigh'].copy() + np.eye(self.adj.shape[0])).to(self.device)

        self.adj_g = self.adata.obsm['adj_g']
        self.graph_neigh_g = torch.FloatTensor(
            self.adata.obsm['graph_neigh_g'].copy() + np.eye(self.adj_g.shape[0])).to(self.device)

        self.dim_input  = self.features.shape[1]
        self.dim_output = dim_output

        if self.datatype in ['Stereo', 'Slide']:
            print('Building sparse matrix ...')
            self.adj   = preprocess_adj_sparse(self.adj).to(self.device)
            self.adj_g = preprocess_adj_sparse(self.adj_g).to(self.device)
        else:
            self.adj   = torch.FloatTensor(preprocess_adj(self.adj)).to(self.device)
            self.adj_g = torch.FloatTensor(preprocess_adj(self.adj_g)).to(self.device)

        if load_para:
            self.model = Encoder(self.dim_input, self.dim_output,
                                 self.graph_neigh, self.graph_neigh_g).to(self.device)

    def train(self):
        if not self.load_para:
            self.model = Encoder(self.dim_input, self.dim_output,
                                 self.graph_neigh, self.graph_neigh_g).to(self.device)

        self.loss_CSL = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay)

        print('Begin to train ST data...')
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            self.features_a = permutation(self.features)

            (self.x_bar, ret, ret_a,
             self.x_bar_g, ret_g, ret_a_g,
             self.H_s, self.H_g, self.H_c) = self.model(
                self.features, self.features_a, self.adj, self.adj_g)

            loss_sl = (self.loss_CSL(ret,   self.label_CSL)
                     + self.loss_CSL(ret_a,  self.label_CSL)
                     + self.loss_CSL(ret_g,  self.label_CSL)
                     + self.loss_CSL(ret_a_g, self.label_CSL))

            loss_rec = F.mse_loss(self.features, (self.x_bar + self.x_bar_g) / 2)
            loss = self.alpha * loss_rec + self.beta * loss_sl

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        print("Optimization finished for ST data!")

        with torch.no_grad():
            self.model.eval()
            (self.x_bar, _, _,
             self.x_bar_g, _, _,
             self.H_s, self.H_g, self.H_c) = self.model(
                self.features, self.features_a, self.adj, self.adj_g)

            self.emb_rec = ((self.x_bar + self.x_bar_g) / 2).detach().cpu().numpy()
            self.emb_s   = self.H_s.detach().cpu().numpy()
            self.emb_g   = self.H_g.detach().cpu().numpy()
            self.emb_c   = self.H_c.detach().cpu().numpy()

            self.adata.obsm['emb']   = self.emb_rec
            self.adata.obsm['emb_s'] = self.emb_s
            self.adata.obsm['emb_g'] = self.emb_g
            self.adata.obsm['emb_c'] = self.emb_c

            if self.save_reconstruct == 'True':
                self.emb_rec[self.emb_rec < 0] = 0
                self.emb_rec = sklearn.preprocessing.normalize(self.emb_rec, axis=1, norm='max')
                self.adata.layers['GEvoST_ReX'] = self.emb_rec

            return self.adata

    def best_model(self, model):
        self.features   = model.features
        self.features_a = model.features_a
        self.adj        = model.adj
        self.adj_g      = model.adj_g

        with torch.no_grad():
            self.model.eval()
            (self.x_bar, _, _,
             self.x_bar_g, _, _,
             self.H_s, self.H_g, self.H_c) = self.model(
                self.features, self.features_a, self.adj, self.adj_g)

            self.emb_rec = ((self.x_bar + self.x_bar_g) / 2).detach().cpu().numpy()
            self.emb_s   = self.H_s.detach().cpu().numpy()
            self.emb_g   = self.H_g.detach().cpu().numpy()
            self.emb_c   = self.H_c.detach().cpu().numpy()

            self.adata.obsm['emb']   = self.emb_rec
            self.adata.obsm['emb_s'] = self.emb_s
            self.adata.obsm['emb_g'] = self.emb_g
            self.adata.obsm['emb_c'] = self.emb_c

            if self.save_reconstruct == 'True':
                self.emb_rec[self.emb_rec < 0] = 0
                self.adata.layers['GEvoST_ReX'] = self.emb_rec

            return self.adata
