import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import networkx as nx
import os

def calculate_pseudotime(embedding_path, cluster_path, raw_data_path, output_directory):
    # Step 1: Load the embeddings and cluster labels
    embedding = pd.read_csv(embedding_path, index_col=0)
    clusters = pd.read_csv(cluster_path, index_col=0)
    raw_df = pd.read_csv(raw_data_path, index_col=0)  # or whatever your raw file is

    # Merge Stage into embedding using index
    embedding["Stage"] = raw_df.loc[embedding.index, "Stage"].values

    # Merge cluster info into embedding
    embedding["Cluster"] = clusters["Celltype"]

    # Step 2: Compute cluster centers 
    cluster_centers = embedding.groupby("Cluster").mean()
    print("Cluster centers shape:", cluster_centers.shape)

    # Step 3: Compute pseudotime based on Euclidean distance from a chosen root cluster ===
    root_cluster = embedding.groupby("Cluster")["Stage"].mean().idxmin()  #cluster_centers.index[0]  # or specify manually
    distances = cdist([cluster_centers.loc[root_cluster]], cluster_centers, metric="euclidean").flatten()
    pseudotime = pd.Series(distances, index=cluster_centers.index)

    # Map pseudotime back to cells
    embedding["Pseudotime"] = embedding["Cluster"].map(pseudotime)

    print(embedding["Cluster"].value_counts())
    #print(embedding["Pseudotime"].describe())

    # Step 4: Output pseudotime and MST edges ===
    os.makedirs(output_directory, exist_ok=True)
    embedding.to_csv(f"{output_directory}/pseudotime_results.csv")
    #nx.write_edgelist(mst, "trajectory_mst.edgelist")

    print("Pseudotime calculated.")


