import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA


def detect_outliers_zscore(data, threshold=2):
    """Detect outliers using Z-score method"""
    data = data.squeeze()
    z_scores = np.abs(stats.zscore(data))
    return np.where(z_scores > threshold)[0]


def detect_and_plot_outliers(df, group_col='label1', data_col='z_profile_norm'):
    outlier_cells = dict()

    for group, df_group in df.groupby(group_col):
        if len(df_group) <= 2:
            continue

        pca_outlier = PCA(n_components=1)
        X_outlier = pca_outlier.fit_transform(np.vstack(df_group[data_col])).T
        outlier_pc = X_outlier[0]
        outlier_is = detect_outliers_zscore(outlier_pc)

        if len(outlier_is) > 0:
            outlier_cells_group = list(df_group.iloc[outlier_is].index.astype(int))
            print("="*60)
            print(group, '?', outlier_cells_group)
            print(list(df_group.index.astype(int))[:10])

            outlier_cells[group] = outlier_cells_group

            bins = np.linspace(X_outlier.min() - 0.1, X_outlier.max() + 0.1, 11, endpoint=True)
            plt.figure(figsize=(10, 1.5))
            title = f"{group} n={len(outlier_pc)}\nn={len(outlier_cells_group)}: {outlier_cells_group[:3]}"
            if len(outlier_cells_group) > 3:
                title = title[:-1] + ', ...]'
            plt.title(title)
            sns.histplot(outlier_pc, color='gray', label='Data', bins=bins)
            sns.histplot(outlier_pc[outlier_is], color='r', label='Outlier', alpha=.5, bins=bins)
            plt.legend()
            plt.show()
            print("=" * 60)

    return outlier_cells