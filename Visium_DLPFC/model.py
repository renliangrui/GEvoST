import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class Discriminator(nn.Module):
    def __init__(self, n_h):
        super().__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)
        for m in self.modules():
            if isinstance(m, nn.Bilinear):
                torch.nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x  = c.expand_as(h_pl)
        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)
        if s_bias1 is not None: sc_1 += s_bias1
        if s_bias2 is not None: sc_2 += s_bias2
        return torch.cat((sc_1, sc_2), 1)


class AvgReadout(nn.Module):
    def forward(self, emb, mask=None):
        vsum    = torch.mm(mask, emb)
        row_sum = torch.sum(mask, 1)
        row_sum = row_sum.expand((vsum.shape[1], row_sum.shape[0])).T
        return F.normalize(vsum / row_sum, p=2, dim=1)


class Encoder(Module):
    def __init__(self, in_features, out_features, graph_neigh, graph_neigh_g,
                 dropout=0.0, act=F.relu):
        super().__init__()
        self.in_features   = in_features
        self.out_features  = out_features
        self.graph_neigh   = graph_neigh
        self.graph_neigh_g = graph_neigh_g
        self.dropout       = dropout
        self.act           = act

        self.weight1 = Parameter(torch.FloatTensor(in_features, out_features))
        self.weight2 = Parameter(torch.FloatTensor(in_features, out_features))
        self.weight4 = Parameter(torch.FloatTensor(out_features, in_features))
        self.weight5 = Parameter(torch.FloatTensor(out_features, in_features))
        self.reset_parameters()

        self.disc = Discriminator(out_features)
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight1)
        torch.nn.init.xavier_uniform_(self.weight2)
        torch.nn.init.xavier_uniform_(self.weight4)
        torch.nn.init.xavier_uniform_(self.weight5)

    def gcn(self, feat, adj, weight):
        z = F.dropout(feat, self.dropout, self.training)
        z = torch.mm(z, weight)
        z = torch.mm(adj, z)
        return z, self.act(z)

    def gcn_decoder(self, H, adj, weight):
        x_bar = torch.mm(H, weight)
        return torch.mm(adj, x_bar)

    def forward(self, feat, feat_a, adj, adj_g):
        H_s,   emb_s   = self.gcn(feat,   adj, self.weight1)
        H_s_a, emb_s_a = self.gcn(feat_a, adj, self.weight1)

        g   = self.sigm(self.read(emb_s,   self.graph_neigh))
        g_a = self.sigm(self.read(emb_s_a, self.graph_neigh))
        ret_s   = self.disc(g,   emb_s,   emb_s_a)
        ret_s_a = self.disc(g_a, emb_s_a, emb_s)

        H_g,   emb_g   = self.gcn(feat,   adj_g, self.weight2)
        H_g_a, emb_g_a = self.gcn(feat_a, adj_g, self.weight2)

        g_g   = self.sigm(self.read(emb_g,   self.graph_neigh_g))
        g_g_a = self.sigm(self.read(emb_g_a, self.graph_neigh_g))
        ret_g   = self.disc(g_g,   emb_g,   emb_g_a)
        ret_g_a = self.disc(g_g_a, emb_g_a, emb_g)

        H_c = (H_s + H_g) / 2

        x_bar_s = self.gcn_decoder(H_c, adj,   self.weight4)
        x_bar_g = self.gcn_decoder(H_c, adj_g, self.weight5)

        return x_bar_s, ret_s, ret_s_a, x_bar_g, ret_g, ret_g_a, H_s, H_g, H_c
