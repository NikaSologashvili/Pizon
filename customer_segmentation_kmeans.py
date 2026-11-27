"""
Exercise 5: Customer Segmentation using Scatter Chart, KMeans Clustering, and Centroids.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans


PLOTS_DIR = Path("../plots")


class CustomerSegmentationKMeans:
    """
    Segments customers by Annual Income and Spending Score using KMeans,
    adds 'cluster' column to original DataFrame, counts cluster sizes,
    and plots clusters with centroids.
    """

    def __init__(self, csv_path: str = "customer_segmentation.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.features = self.df[["Annual Income", "Spending Score"]]
        self.kmeans = None

    def plot_initial_scatter(self) -> None:
        """Plot raw scatter chart to visually determine the number of clusters."""
        PLOTS_DIR.mkdir(exist_ok=True)
        plt.figure(figsize=(7, 5))
        plt.scatter(
            self.df["Annual Income"],
            self.df["Spending Score"],
            c="steelblue",
            alpha=0.7,
            edgecolors="k",
        )
        plt.xlabel("Annual Income")
        plt.ylabel("Spending Score")
        plt.title("Customer Distribution (Determine Number of Clusters)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "customer_scatter_initial.png", dpi=150)
        plt.show()
        plt.close()

    def apply_kmeans(self, n_clusters: int = 5) -> None:
        """Fit KMeans, add 'cluster' column, print value_counts(), and plot with centroids."""
        PLOTS_DIR.mkdir(exist_ok=True)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(self.features)

        self.df["cluster"] = clusters
        centroids = self.kmeans.cluster_centers_

        print("\n=== Exercise 5: Customer Segmentation (KMeans) ===")
        print(f"Chosen number of clusters (from scatter chart): {n_clusters}")
        print("Number of customers in each cluster (.value_counts()):")
        print(self.df["cluster"].value_counts().sort_index())

        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            self.df["Annual Income"],
            self.df["Spending Score"],
            c=self.df["cluster"],
            cmap="viridis",
            alpha=0.75,
            edgecolors="k",
            label="Customers",
        )
        plt.scatter(
            centroids[:, 0],
            centroids[:, 1],
            c="red",
            marker="X",
            s=220,
            edgecolors="black",
            label="Centroids",
        )
        plt.xlabel("Annual Income")
        plt.ylabel("Spending Score")
        plt.title(f"Customer Segmentation (KMeans, k={n_clusters}) with Centroids")
        plt.colorbar(scatter, label="Cluster")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "customer_clusters_centroids.png", dpi=150)
        plt.show()
        plt.close()


if __name__ == "__main__":
    segmenter = CustomerSegmentationKMeans("../customer_segmentation.csv")
    segmenter.plot_initial_scatter()
    segmenter.apply_kmeans(n_clusters=5)
