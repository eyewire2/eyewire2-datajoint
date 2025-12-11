import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.metrics.cluster import contingency_matrix


def plot_confusion_matrix(y_true, y_pred):
    print(f"{metrics.rand_score(y_true, y_pred)=:.2f}")
    print(f"{metrics.adjusted_rand_score(y_true, y_pred)=:.2f}")
    print(f"{metrics.homogeneity_score(y_true, y_pred)=:.2f}")
    print(f"{metrics.completeness_score(y_true, y_pred)=:.2f}")
    print(f"{metrics.v_measure_score(y_true, y_pred)=:.2f}")
    print(f"{metrics.fowlkes_mallows_score(y_true, y_pred)=:.2f}")

    cm = contingency_matrix(y_true, y_pred)

    # ----------------------------------------
    # Hungarian algorithm to maximize diagonal
    # (convert to cost matrix by negating cm)
    # ----------------------------------------
    row_ind, col_ind = linear_sum_assignment(-cm)

    # Reorder columns (cluster labels)
    cm_reordered = cm[:, col_ind].astype(float)
    cm_reordered[cm_reordered == 0] = np.nan
    # cm_reordered /= np.sum(cm_reordered, axis=0)

    # Also reorder unique predicted labels for axis labeling
    unique_true = np.unique(y_true)
    unique_clusters = np.unique(y_pred)
    clusters_reordered = unique_clusters[col_ind]

    # ----------------------------------------
    # PLOT: Cluster → True (diagonalized)
    # Just transpose the reordered matrix
    # ----------------------------------------
    plt.figure(figsize=(12, 8))
    sns.heatmap(cm_reordered, annot=False, cmap='viridis', square=True, linecolor='lightgray', linewidths=0.1, vmin=1)
    plt.xlabel("Cluster label")
    plt.ylabel("True label")
    plt.xticks(np.arange(len(clusters_reordered)) + 0.5, clusters_reordered, fontsize=10, rotation=90)
    plt.yticks(np.arange(len(unique_true)) + 0.5, unique_true, fontsize=10, rotation=0)
    plt.show()



