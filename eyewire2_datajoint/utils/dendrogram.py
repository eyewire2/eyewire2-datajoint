from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.linalg import inv
from scipy.spatial.distance import pdist, squareform
from scipy.stats import variation
from sklearn.covariance import LedoitWolf


# ============================================================================
# Publication-Quality Dendrogram from Leiden Clusters
# Following the method from single-cell papers (e.g., Shekhar et al.)
# ============================================================================

class ClusterDendrogram:
    """
    Build hierarchical dendrogram from pre-computed cluster assignments.

    This method:
    1. Computes average feature vectors per cluster
    2. Filters features by expression level and variability
    3. Hierarchically clusters the cluster centroids
    4. Provides bootstrap confidence (if using pvclust in R) or dendrogram
    """

    def __init__(self, data, cluster_labels, feature_names=None):
        """
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            Data matrix (samples × features)
        cluster_labels : array-like, shape (n_samples,)
            Leiden (or any) cluster assignments for each sample
        feature_names : list, optional
            Names of features
        """
        self.data = np.array(data)
        self.cluster_labels = np.array(cluster_labels)
        self.n_samples, self.n_features = self.data.shape

        if feature_names is None:
            self.feature_names = [f"Feature_{i}" for i in range(self.n_features)]
        else:
            self.feature_names = feature_names

        self.clusters = np.unique(cluster_labels)
        self.n_clusters = len(self.clusters)

    def compute_cluster_averages(self, log_transform=False, pseudocount=1):
        """
        Compute average feature vector for each cluster.

        Parameters:
        -----------
        log_transform : bool
            Whether to log-transform averages (log(x + pseudocount))
        pseudocount : float
            Pseudocount to add before log transformation

        Returns:
        --------
        avg_features : array, shape (n_clusters, n_features)
            Average feature matrix (clusters × features)
        """
        avg_features = np.zeros((self.n_clusters, self.n_features))

        for i, cluster in enumerate(self.clusters):
            cluster_mask = self.cluster_labels == cluster
            cluster_data = self.data[cluster_mask, :]
            avg_features[i, :] = cluster_data.mean(axis=0)

        # Log-transform if requested
        if log_transform:
            avg_features = np.log(avg_features + pseudocount)

        self.avg_features = avg_features
        return avg_features

    def filter_features(self, min_value=0.1, min_cv=0.1):
        """
        Filter features by average value and variability.

        Parameters:
        -----------
        min_value : float
            Minimum average value across clusters
        min_cv : float
            Minimum coefficient of variation (CV = std/mean)

        Returns:
        --------
        filtered_features : array
            Filtered feature matrix
        selected_features : list
            Names of selected features
        """
        if not hasattr(self, 'avg_features'):
            raise ValueError("Run compute_cluster_averages() first")

        # Filter by minimum value
        mean_values = self.avg_features.mean(axis=0)
        value_mask = mean_values >= min_value

        # Filter by coefficient of variation
        # CV = std / mean (for each feature across clusters)
        cv = variation(self.avg_features, axis=0)
        cv_mask = cv >= min_cv

        # Combine filters
        feature_mask = value_mask & cv_mask

        self.filtered_features = self.avg_features[:, feature_mask]
        self.selected_features = [self.feature_names[i]
                                  for i in range(self.n_features) if feature_mask[i]]

        print(f"Feature filtering results:")
        print(f"  Total features: {self.n_features}")
        print(f"  Value filter (≥{min_value}): {value_mask.sum()} passed")
        print(f"  CV filter (≥{min_cv}): {cv_mask.sum()} passed")
        print(f"  Both filters: {feature_mask.sum()} passed")
        print(f"  Percentage retained: {100 * feature_mask.sum() / self.n_features:.1f}%")

        return self.filtered_features, self.selected_features

    def compute_distance_matrix(self, metric='euclidean'):
        """
        Compute pairwise distances between cluster centroids.

        Parameters:
        -----------
        metric : str
            Distance metric: 'euclidean', 'correlation', 'cosine', etc.

        Returns:
        --------
        dist_matrix : array, shape (n_clusters, n_clusters)
            Pairwise distance matrix
        """
        if not hasattr(self, 'filtered_features'):
            raise ValueError("Run filter_features() first")

        # Compute pairwise distances
        distances = pdist(self.filtered_features, metric=metric)
        self.dist_matrix = squareform(distances)
        self.metric = metric

        return self.dist_matrix

    def hierarchical_cluster(self, method='average'):
        """
        Perform hierarchical clustering on cluster centroids.

        Parameters:
        -----------
        method : str
            Linkage method: 'average', 'complete', 'ward', 'single'
            Paper uses 'average' (UPGMA)

        Returns:
        --------
        Z : array
            Linkage matrix from scipy
        """
        if not hasattr(self, 'dist_matrix'):
            raise ValueError("Run compute_distance_matrix() first")

        # Perform hierarchical clustering
        distances = pdist(self.filtered_features, metric=self.metric)
        self.Z = linkage(distances, method=method)
        self.method = method

        return self.Z

    def plot_dendrogram(self, figsize=(12, 6), show_distances=True,
                        color_threshold=None, title=None):
        """
        Plot the dendrogram with cluster labels.

        Parameters:
        -----------
        figsize : tuple
            Figure size
        show_distances : bool
            Whether to show y-axis (distances)
        color_threshold : float
            Threshold for coloring clusters in dendrogram
        title : str
            Custom title
        """
        if not hasattr(self, 'Z'):
            raise ValueError("Run hierarchical_cluster() first")

        fig, ax = plt.subplots(figsize=figsize)

        # Plot dendrogram
        dendro = dendrogram(
            self.Z,
            labels=self.clusters,
            ax=ax,
            leaf_font_size=11,
            color_threshold=color_threshold if color_threshold else 0,
            above_threshold_color='gray',
        )

        # Formatting
        if title is None:
            title = (f'Hierarchical Clustering of {self.n_clusters} Clusters\n'
                     f'({self.method.capitalize()} linkage, '
                     f'{self.metric.capitalize()} distance, '
                     f'{len(self.selected_features)} features)')

        ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
        ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')

        if show_distances:
            ax.set_ylabel(f'{self.metric.capitalize()} Distance',
                          fontsize=12, fontweight='bold')
        else:
            ax.set_yticks([])

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.tick_params("x", rotation=90)

        plt.tight_layout()
        return fig, dendro

    def plot_heatmap_with_dendrogram(self, top_n_features=50, figsize=(14, 10)):
        """
        Plot heatmap of top variable features with dendrogram.

        Parameters:
        -----------
        top_n_features : int
            Number of most variable features to display
        figsize : tuple
            Figure size
        """
        if not hasattr(self, 'Z'):
            raise ValueError("Run hierarchical_cluster() first")

        # Select top variable features
        feature_vars = np.var(self.filtered_features, axis=0)
        top_idx = np.argsort(feature_vars)[-top_n_features:]

        plot_data = self.filtered_features[:, top_idx]
        plot_features = [self.selected_features[i] for i in top_idx]

        # Plot
        g = sns.clustermap(
            plot_data.T,  # Transpose: features × clusters
            row_cluster=False,  # Don't cluster features
            col_linkage=self.Z,  # Use our dendrogram
            cmap='RdBu_r',
            center=0,
            figsize=figsize,
            xticklabels=self.clusters,
            yticklabels=plot_features if top_n_features <= 100 else False,
            cbar_kws={'label': 'Feature Value'},
            dendrogram_ratio=0.15,
            colors_ratio=0.03
        )

        g.ax_heatmap.set_xlabel('Cluster')
        g.ax_heatmap.set_ylabel('Feature')
        return g



class PairwiseDiscriminability:
    """
    Compute pairwise Mahalanobis-based discriminability (multivariate d-prime)
    """

    def __init__(self, regularization='ledoit_wolf'):
        """
        Parameters:
        -----------
        regularization : str
            'ledoit_wolf' - Ledoit-Wolf shrinkage (recommended for high-dim)
            'diagonal' - Diagonal loading
            None - No regularization
        """
        self.regularization = regularization
        self.results_ = None

    def _regularized_covariance(self, X1, X2):
        """Compute pooled covariance with regularization"""
        if self.regularization == 'ledoit_wolf':
            lw1 = LedoitWolf().fit(X1)
            lw2 = LedoitWolf().fit(X2)
            pooled_cov = (lw1.covariance_ + lw2.covariance_) / 2
        elif self.regularization == 'diagonal':
            cov1 = np.cov(X1.T)
            cov2 = np.cov(X2.T)
            pooled_cov = (cov1 + cov2) / 2
            # Diagonal loading
            pooled_cov += np.eye(pooled_cov.shape[0]) * 0.01 * np.trace(pooled_cov) / pooled_cov.shape[0]
        else:
            cov1 = np.cov(X1.T)
            cov2 = np.cov(X2.T)
            pooled_cov = (cov1 + cov2) / 2
            pooled_cov += np.eye(pooled_cov.shape[0]) * 1e-6  # numerical stability

        return pooled_cov

    def _mahalanobis_dprime(self, X1, X2):
        """Compute Mahalanobis-based d-prime"""
        mu1 = np.mean(X1, axis=0)
        mu2 = np.mean(X2, axis=0)

        pooled_cov = self._regularized_covariance(X1, X2)

        diff = mu1 - mu2
        try:
            d_prime = np.sqrt(diff @ inv(pooled_cov) @ diff)
        except np.linalg.LinAlgError:
            # If inversion fails, use pseudo-inverse
            d_prime = np.sqrt(diff @ np.linalg.pinv(pooled_cov) @ diff)

        return d_prime

    def fit(self, X, labels):
        """
        Compute all pairwise discriminabilities

        Parameters:
        -----------
        X : array (n_samples, n_features)
        labels : array (n_samples,) - class labels

        Returns:
        --------
        self
        """
        self.labels_ = np.unique(labels)
        n_classes = len(self.labels_)

        print(f"Computing pairwise discriminability for {n_classes} classes...")
        print(f"Total pairs: {n_classes * (n_classes - 1) // 2}")

        # Initialize results storage
        results = []

        # Compute pairwise discriminabilities
        for i, j in combinations(range(n_classes), 2):
            label_i, label_j = self.labels_[i], self.labels_[j]
            X_i = X[labels == label_i]
            X_j = X[labels == label_j]

            disc = self._mahalanobis_dprime(X_i, X_j)

            results.append({
                'class_1': label_i,
                'class_2': label_j,
                'dprime': disc,
                'n_samples_1': len(X_i),
                'n_samples_2': len(X_j)
            })

        self.results_ = pd.DataFrame(results)
        return self

    def get_matrix(self):
        """Get discriminability as a symmetric matrix"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        n_classes = len(self.labels_)
        matrix = np.zeros((n_classes, n_classes))

        for _, row in self.results_.iterrows():
            i = np.where(self.labels_ == row['class_1'])[0][0]
            j = np.where(self.labels_ == row['class_2'])[0][0]
            matrix[i, j] = row['dprime']
            matrix[j, i] = row['dprime']

        return pd.DataFrame(matrix, index=self.labels_, columns=self.labels_)

    def get_summary_stats(self):
        """Get summary statistics of pairwise discriminabilities"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        stats = {
            'mean_dprime': self.results_['dprime'].mean(),
            'median_dprime': self.results_['dprime'].median(),
            'std_dprime': self.results_['dprime'].std(),
            'min_dprime': self.results_['dprime'].min(),
            'max_dprime': self.results_['dprime'].max(),
            'n_pairs': len(self.results_)
        }

        return pd.Series(stats)

    def plot_distribution(self, bins=50, figsize=(10, 6)):
        """Plot distribution of pairwise discriminabilities"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Histogram
        axes[0].hist(self.results_['dprime'], bins=bins, edgecolor='black', alpha=0.7)
        axes[0].axvline(self.results_['dprime'].mean(), color='red',
                        linestyle='--', label=f"Mean: {self.results_['dprime'].mean():.2f}")
        axes[0].axvline(self.results_['dprime'].median(), color='orange',
                        linestyle='--', label=f"Median: {self.results_['dprime'].median():.2f}")
        axes[0].set_xlabel("d-prime")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Distribution of Pairwise Discriminabilities")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Sorted values
        sorted_dprimes = self.results_.sort_values('dprime')['dprime'].values
        axes[1].plot(sorted_dprimes, marker='o', markersize=2, linestyle='-', linewidth=0.5)
        axes[1].set_xlabel("Pair Index (sorted)")
        axes[1].set_ylabel("d-prime")
        axes[1].set_title("Sorted Pairwise Discriminabilities")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_heatmap(self, figsize=(12, 10), cmap='viridis', vmax=None):
        """Plot heatmap of discriminability matrix"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        matrix = self.get_matrix()

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(matrix, cmap=cmap, square=True, ax=ax, vmax=vmax)
        ax.tick_params('both', labelsize=8)
        ax.set_title("Pairwise Discriminability Matrix")
        plt.tight_layout()
        return fig

    def get_most_discriminable(self, n=10):
        """Get top N most discriminable pairs"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        return self.results_.nlargest(n, 'dprime')

    def get_least_discriminable(self, n=10):
        """Get top N least discriminable pairs"""
        if self.results_ is None:
            raise ValueError("Must call fit() first")

        return self.results_.nsmallest(n, 'dprime')
