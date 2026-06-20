import anndata
import numpy as np
import umap
from matplotlib import pyplot as plt
import warnings
import os
import torch
import pandas as pd
import scanpy as sc
from DyGETST import gevost
import warnings


def res_search_fixed_clus(adata, fixed_clus_count, increment=0.02):
    '''
        arg1(adata)[AnnData matrix]
        arg2(fixed_clus_count)[int]

        return:
            resolution[int]
    '''
    for res in sorted(list(np.arange(0.2, 2.5, increment)), reverse=True):
        sc.tl.leiden(adata, random_state=0, resolution=res)
        count_unique_leiden = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
        if count_unique_leiden == fixed_clus_count:
            break
    return res


if __name__ == '__main__':
    warnings.filterwarnings("ignore")

    # ### Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    # ################ Path setting
    data_root = './Spatial_data/1.DLPFC/'

    # ### all DLPFC folder list
    proj_list = ['151507', '151508', '151509', '151510',
                 '151669', '151670', '151671', '151672',
                 '151673', '151674', '151675', '151676']

    NMI_list = []
    ARI_list = []
    # for proj_idx in range(len(proj_list)):

    proj_idx = 11
    alpha = 10
    beta = 0.001
    data_name = proj_list[proj_idx]

    # ### set saving result path
    save_root = './For_DLPFC/single/results/' + data_name + '/'

    if not os.path.exists(save_root):
        os.mkdir(save_root)

    print('===== Project ' + str(proj_idx + 1) + ' : ' + data_name)
    file_fold = f'{data_root}/{data_name}'

    adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
    adata.var_names_make_unique()
    adata.raw = adata

    # ### read the annotations
    Ann_df = pd.read_csv(f'{data_root}/{data_name}/metadata.tsv', sep='\t')
    Ann_df_layer = Ann_df['layer_guess_reordered']
    adata.obs['Ground_Truth'] = Ann_df_layer.values

    adata = adata[~pd.isnull(adata.obs['Ground_Truth'])]
    if data_name in ['151507', '151508', '151509', '151510']:
        genelist = ["ADCYAP1", "CACNA2D2", "CALB1", "MARC1", "MB", "LPL"]
    elif data_name in ['151673', '151674', '151675', '151676']:
        genelist = ["ATP2B4", "RASGRF2", "LAMP5", "NEFH", "NTNG2", "B3GALT2"]

    sc.pl.stacked_violin(adata, genelist, groupby='Ground_Truth', figsize=(10, 6), swap_axes=True, dodge=True, show=False)
    plt.savefig(save_root + 'marker_genes_RAW.jpg', bbox_inches='tight', dpi=300)
    plt.show()

    sc.pl.matrixplot(adata, genelist, groupby='Ground_Truth', dendrogram=True, swap_axes=True, cmap='Blues', show=False)
    plt.savefig(save_root + 'marker_genes_matrixplot_RAW.jpg', bbox_inches='tight', dpi=300)
    plt.show()

    # ### Training the model
    # define model
    model = gevost(adata, alpha=alpha, beta=beta, device=device, save_reconstruct='True')

    # train model
    adata = model.train()

    # save adata
    adata.write(save_root + 'adata_imputed.h5ad')

    # ### orginal
    fig, axs = plt.subplots(1, 6, figsize=(15, 10))
    title_font = {'fontsize': 12, 'fontweight': 'bold', 'fontname': 'Times New Roman'}
    for i, gene in enumerate(genelist):
        sc.pl.spatial(adata, img_key="hires", color=gene, show=False, ax=axs[i], vmax='p99', size=2)
        axs[i].set_title(gene, fontdict=title_font)
        axs[i].axis('off')  # Òþ²Øºá×ÝÖá

    plt.tight_layout()
    plt.savefig(save_root + 'marker_genes_spatial_RAW.jpg', bbox_inches='tight', dpi=300)
    plt.show()

    # ### impute
    fig, axs = plt.subplots(1, 6, figsize=(15, 10))
    title_font = {'fontsize': 12, 'fontweight': 'bold', 'fontname': 'Times New Roman'}
    for i, gene in enumerate(genelist):
        sc.pl.spatial(adata, img_key="hires", color=gene, show=False, ax=axs[i],
                      layer='GEvoST_ReX', vmax='p99', size=2)
        axs[i].set_title(gene, fontdict=title_font)
        axs[i].axis('off')  # Òþ²Øºá×ÝÖá

    plt.tight_layout()
    plt.savefig(save_root + 'marker_genes_spatial_impute.jpg', bbox_inches='tight', dpi=300)
    plt.show()

    # marker genes imputation
    plot_gene = genelist[0]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'marker_genes_'+plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    plot_gene = genelist[1]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'DyGST_marker_genes_' + plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    plot_gene = genelist[2]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'marker_genes_' + plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    plot_gene = genelist[3]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'marker_genes_' + plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    plot_gene = genelist[4]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'marker_genes_' + plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    plot_gene = genelist[5]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[0], title='RAW_' + plot_gene,
                  vmax='p99', spot_size=150)
    plt.axis('off')
    sc.pl.spatial(adata, img_key="hires", color=plot_gene, show=False, ax=axs[1], title='GEvoST_' + plot_gene,
                  layer='GEvoST_ReX', vmax='p99', spot_size=150)
    plt.savefig(save_root + 'marker_genes_' + plot_gene + '.jpg', bbox_inches='tight', dpi=300)
    plt.axis('off')
    plt.show()

    # marker gene vis violin plot
    sc.pl.stacked_violin(adata, genelist, groupby='Ground_Truth',
                         figsize=(10, 6), layer='GEvoST_ReX', dodge=True, swap_axes=True, show=False)
    plt.savefig(save_root + 'marker_genes_imputation.jpg', bbox_inches='tight', dpi=300)
    plt.show()

    sc.pl.matrixplot(adata, genelist, 'Ground_Truth', layer='GEvoST_ReX', dendrogram=True, swap_axes=True, cmap='Blues',
                     standard_scale='var', show=False)
    plt.savefig(save_root + 'marker_genes_matrixplot_imputed.jpg', bbox_inches='tight', dpi=300)
    plt.show()



