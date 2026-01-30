import pandas as pd
import numpy as np
import networkx as nx
from sklearn.neighbors import NearestNeighbors

def graph_connectivity(embedding, labels, k):
    """
    Calculate Graph Connectivity (GC) score.

    Parameters
    ----------
    embedding : np.ndarray
        Shape (n_cells, d), learned embedding
    labels : np.ndarray or list
        Shape (n_cells,), cell identity labels
    k : int
        Number of neighbors for kNN graph

    Returns
    -------
    gc_score : float
        Graph Connectivity score in (0, 1]
    """

    labels = np.array(labels)
    unique_labels = np.unique(labels)

    # ----- Step 1: Build kNN graph on embedding -----
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(embedding)
    distances, indices = nbrs.kneighbors(embedding)

    G = nx.Graph()

    # Add edges (skip self-loop at index 0)
    for i in range(indices.shape[0]):
        for j in indices[i][1:]:
            G.add_edge(i, j)

    # ----- Step 2: Compute GC for each label -----
    gc_per_label = []

    for c in unique_labels:
        Nc = np.where(labels == c)[0]   # nodes with label c

        if len(Nc) <= 1:
            gc_per_label.append(1.0)
            continue

        # Subgraph G(Nc, Ec)
        subgraph = G.subgraph(Nc)

        # Largest Connected Component (LCC)
        lcc_size = max(len(comp) for comp in nx.connected_components(subgraph))

        gc_c = lcc_size / len(Nc)
        gc_per_label.append(gc_c)

    # ----- Step 3: Average over labels -----
    gc_score = np.mean(gc_per_label)

    return gc_score


'''
if __name__ == "__main__":
    # Load embedding
    embedding_df = pd.read_csv("Output/pseudotime_results.csv", index_col=0)

    # Replace 'Stage' with the column name for your cell identity labels
    labels = embedding_df['Stage'].values

    # Drop label column from embedding
    embedding = embedding_df.drop(columns=['Stage', 'Cluster', 'Pseudotime']).values
    
    # Compute GC score
    k = 40  # number of neighbors in kNN
    gc_score = graph_connectivity(embedding, labels, k=k)
    print(f"Graph Connectivity (GC) score for k={k}: {gc_score:.4f}")
    '''