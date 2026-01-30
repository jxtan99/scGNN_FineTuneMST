import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os


def construct_trajectory(embedding_path, pseudotime_path, n_clusters, output_directory):
    # Step 1: Load data 
    embedding = pd.read_csv(embedding_path, index_col=0)
    pseudotime_data = pd.read_csv(pseudotime_path, index_col=0)

    # Add pseudotime column
    embedding["Pseudotime"] = pseudotime_data["Pseudotime"].values

    # Step 2: Generate clusters using KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    embedding["Cluster"] = kmeans.fit_predict(embedding.iloc[:, :-1])  # exclude pseudotime column

    # Step 3: Compute cluster centroids and average pseudotime per cluster
    cluster_centers = embedding.groupby("Cluster").mean(numeric_only=True)
    cluster_pseudotime = embedding.groupby("Cluster")["Pseudotime"].mean()

    print(f"Cluster centers shape: {cluster_centers.shape}")

    # Step 4: Compute Euclidean distance between cluster centers 
    dist_matrix = cdist(cluster_centers.drop(columns=["Pseudotime"]).values,
                        cluster_centers.drop(columns=["Pseudotime"]).values,
                        metric='euclidean')
    clusters = cluster_centers.index.tolist()

    # Step 5: Build MST using NetworkX 
    G = nx.Graph()
    for i, ci in enumerate(clusters):
        for j, cj in enumerate(clusters):
            if i < j:
                G.add_edge(ci, cj, weight=dist_matrix[i, j])

    mst = nx.minimum_spanning_tree(G)

    # Step 6: Direct MST based on pseudotime 
    start_cluster = cluster_pseudotime.idxmin()  # lowest pseudotime = root
    directed_mst = nx.DiGraph()
    directed_mst.add_nodes_from(mst.nodes())

    def direct_edges(node, visited):
        visited.add(node)
        neighbors = [n for n in mst.neighbors(node) if n not in visited]
        for n in neighbors:
            if cluster_pseudotime[n] >= cluster_pseudotime[node]:
                directed_mst.add_edge(node, n)
            else:
                directed_mst.add_edge(n, node)
            direct_edges(n, visited)

    direct_edges(start_cluster, set())

    # Step 7: Visualize trajectory 
    # PCA for visualizing individual cells
    pca_cells = PCA(n_components=2)
    cell_coords = pca_cells.fit_transform(embedding.drop(columns=["Pseudotime", "Cluster"]).values)

    # Assign 2D coords back to the embedding
    embedding["X"] = cell_coords[:, 0]
    embedding["Y"] = cell_coords[:, 1]

    # Compute centroid coordinates in the 2D scatter
    centroid_coords = embedding.groupby("Cluster")[["X", "Y"]].mean().to_dict("index")

    plt.figure(figsize=(9, 7))

    # Cell-level scatter plot
    plt.scatter(
        embedding["X"], embedding["Y"],
        c=embedding["Pseudotime"], cmap="viridis_r",
        s=8, alpha=0.7
    )

    # Draw MST edges using centroid positions
    for a, b in directed_mst.edges():
        x1, y1 = centroid_coords[a]["X"], centroid_coords[a]["Y"]
        x2, y2 = centroid_coords[b]["X"], centroid_coords[b]["Y"]
        plt.plot([x1, x2], [y1, y2], linewidth=2, color="black")

    # Draw centroid nodes
    for cluster, xy in centroid_coords.items():
        plt.scatter(xy["X"], xy["Y"], c="red", s=120, edgecolors="black", zorder=10)
        plt.text(xy["X"], xy["Y"], str(cluster), fontsize=10, color="white",
                ha="center", va="center", zorder=11)

    plt.title("Trajectory")
    cbar = plt.colorbar(label="Pseudotime")
    #cbar.ax.invert_yaxis()
    plt.axis("off")
    plt.tight_layout()
    os.makedirs(output_directory, exist_ok=True)
    plt.savefig(f"{output_directory}/trajectory_plot.png", dpi=300)
    plt.show()

    print("\n Trajectory generated successfully!")
    print(" - Visualization saved as", f"{output_directory}/trajectory_plot.png")
