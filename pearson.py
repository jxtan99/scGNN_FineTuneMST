import os
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from scipy.stats import pearsonr
from scipy.spatial.distance import cdist
import networkx as nx
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import umap.umap_ as umap
from model import AE
from graph_function import generateAdj
from util_function import loadscExpression
from gae_embedding import GAEembedding
from scipy.optimize import linear_sum_assignment


def calculate_pseudotime_custom(embedding, clusters, stage_labels):
    # Create dataframe for easier manipulation
    df = pd.DataFrame(embedding)
    df["Cluster"] = clusters
    df["Stage"] = stage_labels
    
    # Compute cluster centers
    cluster_centers = df.groupby("Cluster").mean(numeric_only=True)
    
    # Find root cluster (cluster with lowest average stage)
    root_cluster = df.groupby("Cluster")["Stage"].mean().idxmin()
    
    # Compute pseudotime based on Euclidean distance from root cluster
    distances = cdist([cluster_centers.loc[root_cluster].drop(["Stage"])], 
                     cluster_centers.drop(columns=["Stage"]), 
                     metric="euclidean").flatten()
    
    cluster_pseudotime_map = pd.Series(distances, index=cluster_centers.index)
    
    # Map pseudotime back to cells
    pseudotime = np.array([cluster_pseudotime_map[c] for c in clusters])
    
    return pseudotime, cluster_pseudotime_map.to_dict()

def calculate_trajectory_custom(embedding, clusters, pseudotime):
    # Create dataframe
    df = pd.DataFrame(embedding)
    df["Cluster"] = clusters
    df["Pseudotime"] = pseudotime
    
    # Compute cluster centers and average pseudotime per cluster
    cluster_centers = df.groupby("Cluster").mean(numeric_only=True)
    cluster_pseudotime = df.groupby("Cluster")["Pseudotime"].mean()
    
    # Compute distance matrix between cluster centers
    dist_matrix = cdist(cluster_centers.drop(columns=["Pseudotime"]).values,
                       cluster_centers.drop(columns=["Pseudotime"]).values,
                       metric='euclidean')
    
    cluster_ids = cluster_centers.index.tolist()
    
    # Build MST using NetworkX
    G = nx.Graph()
    for i, ci in enumerate(cluster_ids):
        for j, cj in enumerate(cluster_ids):
            if i < j:
                G.add_edge(ci, cj, weight=dist_matrix[i, j])
    
    mst = nx.minimum_spanning_tree(G)
    
    # Direct MST based on pseudotime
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
    
    return directed_mst, cluster_centers, cluster_pseudotime

def run_inference_on_subset(model, matrix, genelist, celllist, stage_labels, args, device, k, n_clusters):
    """
    Run inference on a subset dataset using trained model
    """
    print(f"  Running inference on {len(celllist)} cells...")
    
    # Phase 1: Get AE embeddings
    model.eval()
    with torch.no_grad():
        tensor_data = torch.tensor(matrix, dtype=torch.float32).to(device)
        recon, z = model(tensor_data)
    
    zOut = z.detach().cpu().numpy()
    print(f"  AE embedding shape: {zOut.shape}")
    
    # Phase 2: Build graph and apply GAE
    adj, edgeList = generateAdj(zOut, graphType='KNNgraphML', 
                                para=f'{args.knn_distance}:{k}')
    zOut = GAEembedding(zOut > np.mean(zOut, axis=0), adj, args)
    print(f"  GAE embedding shape: {zOut.shape}")
    
    # Phase 3: Clustering
    clustering = KMeans(n_clusters, random_state=42).fit(zOut)
    clusters = clustering.predict(zOut)
    print(f"  Clustered into {len(np.unique(clusters))} clusters")
    
    # Phase 4: Calculate pseudotime using user's method
    pseudotime, cluster_pt_map = calculate_pseudotime_custom(zOut, clusters, stage_labels)
    print(f"  Pseudotime range: [{pseudotime.min():.4f}, {pseudotime.max():.4f}]")
    
    '''# Phase 5: Calculate trajectory using user's method
    trajectory, cluster_centers, cluster_pseudotime = calculate_trajectory_custom(
        zOut, clusters, pseudotime
    )
    print(f"  Trajectory: {len(trajectory.nodes())} nodes, {len(trajectory.edges())} edges")'''
    
    return pseudotime#zOut, clusters, pseudotime#, trajectory, cluster_centers, cluster_pseudotime

'''def compare_trajectories_custom(traj1, traj2):
    """
    Compare two trajectories by computing edge overlap and structure similarity
    
    Parameters:
    -----------
    traj1, traj2 : NetworkX DiGraph
        Two directed trajectory graphs
        
    Returns:
    --------
    similarity : float
        Trajectory similarity score (0-1)
    """
    # Get edges from both trajectories
    edges1 = set(traj1.edges())
    edges2 = set(traj2.edges())
    
    # Get common nodes
    nodes1 = set(traj1.nodes())
    nodes2 = set(traj2.nodes())
    common_nodes = nodes1 & nodes2
    
    if len(common_nodes) < 2:
        return np.nan
    
    # Filter edges to only those between common nodes
    edges1_common = {(u, v) for u, v in edges1 if u in common_nodes and v in common_nodes}
    edges2_common = {(u, v) for u, v in edges2 if u in common_nodes and v in common_nodes}
    
    # Calculate Jaccard similarity of edges
    if len(edges1_common) == 0 and len(edges2_common) == 0:
        return 1.0  # Both have no edges, perfect match
    
    intersection = len(edges1_common & edges2_common)
    union = len(edges1_common | edges2_common)
    
    jaccard = intersection / union if union > 0 else 0
    
    return jaccard
'''

'''# ===== VISUALIZATION FUNCTION =====
def save_trajectory_comparison(ref_traj, sub_traj, ref_centers, sub_centers, 
                               ref_pt, sub_pt, removed_stage, output_dir):
    """
    Save trajectory comparison visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # PCA for visualization
    #pca = PCA(n_components=2)

    # UMAP for visualization
    #umap_model = umap.UMAP(n_components=2, random_state=42)
    umap_model = umap.UMAP(
    n_neighbors=30,     # more neighbors → denser local packing
    min_dist=0.1,       # smaller → tighter clusters
    metric="euclidean",
    random_state=42
)
    
    # Reference trajectory
    #ref_coords_2d = umap_model.fit_transform(ref_centers.drop(columns=["Pseudotime", "Cluster"]).values)
    ref_coords_2d = umap_model.fit_transform(ref_centers.drop(columns=["Pseudotime"]).values)

    ref_coords = {list(ref_centers.index)[i]: ref_coords_2d[i] for i in range(len(ref_centers))}
    

    axes[0].set_title(f"Reference (Full Dataset)", fontsize=12, fontweight='bold')
    node_scatter_ref = nx.draw_networkx_nodes(
        ref_traj, ref_coords, ax=axes[0], node_size=500,
        node_color=list(ref_pt.values), cmap='viridis'
    )
    nx.draw_networkx_edges(ref_traj, ref_coords, ax=axes[0], arrows=True, 
                          arrowstyle='-|>', width=2)
    nx.draw_networkx_labels(ref_traj, ref_coords, ax=axes[0], 
                           font_color='white', font_size=9)
    axes[0].axis('off')
    plt.colorbar(node_scatter_ref, ax=axes[0], label="Pseudotime")
    
    # Subset trajectory
    #sub_coords_2d = pca.fit_transform(sub_centers.drop(columns=["Pseudotime"], errors='ignore').values)
    #sub_coords_2d = umap_model.fit_transform(sub_centers.drop(columns=["Pseudotime"], errors='ignore').values)
    #sub_coords_2d = umap_model.fit_transform(sub_centers.drop(columns=["Pseudotime", "Cluster"]).values)
    sub_coords_2d = umap_model.fit_transform(sub_centers.drop(columns=["Pseudotime"]).values)

    sub_coords = {list(sub_centers.index)[i]: sub_coords_2d[i] for i in range(len(sub_centers))}
    
    axes[1].set_title(f"Subset (Stage {removed_stage} Removed)", fontsize=12, fontweight='bold')
    node_scatter_sub = nx.draw_networkx_nodes(
        sub_traj, sub_coords, ax=axes[1], node_size=500,
        node_color=list(sub_pt.values), cmap='viridis'
    )
    nx.draw_networkx_edges(sub_traj, sub_coords, ax=axes[1], arrows=True, 
                          arrowstyle='-|>', width=2)
    nx.draw_networkx_labels(sub_traj, sub_coords, ax=axes[1], 
                           font_color='white', font_size=9)
    axes[1].axis('off')
    plt.colorbar(node_scatter_sub, ax=axes[1], label="Pseudotime")
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'trajectory_comparison_stage_{removed_stage}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path

## NEWLY ADDED TO ALIGN CLUSTER
def align_clusters_by_centers(ref_centers, sub_centers):
    # Distance matrix between reference and subset cluster centers
    dist_matrix = cdist(ref_centers.values, sub_centers.values, metric="euclidean")
        
    # Hungarian algorithm to find best matching
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
        
    # Map: subset cluster → reference cluster
    mapping = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
    return mapping

'''

def evaluate_pearson(args, true_file, n_clusters, k):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Random seed: {args.seed}")
    
    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # ===== STEP 1: Load trained model =====
    print("\n" + "="*60)
    print("STEP 1: Loading Trained Model")
    print("="*60)
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
    
    # Load full dataset to get dimensions
    full_matrix, full_genelist, full_celllist, full_stage_labels = loadscExpression(true_file)
    
    # Initialize and load model
    model = AE(dim=full_matrix.shape[1]).to(device)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"Model loaded from {args.model_path}")
    print(f"Input dimension: {full_matrix.shape[1]}")
    
    # STEP 2: Get reference (full dataset) results 
    print("\n" + "="*60)
    print("STEP 2: Computing Reference Results (Full Dataset)")
    print("="*60)
    
    ref_pseudotime = run_inference_on_subset(
            model, full_matrix, full_genelist, full_celllist, 
            full_stage_labels.values, args, device, k, n_clusters
        )
    
    '''print(f"Reference computed:")
    print(f"  Embedding: {ref_embedding.shape}")
    print(f"  Clusters: {len(np.unique(ref_clusters))}")
    print(f"  Trajectory nodes: {len(ref_trajectory.nodes())}")
    print(f"  Trajectory edges: {len(ref_trajectory.edges())}")'''
    
    # STEP 3: Test on each subset 
    print("\n" + "="*60)
    print("STEP 3: Testing on Subsets (Each Stage Removed)")
    print("="*60)
    
    # Find all subset files
    data_dir = os.path.dirname(true_file)
    subset_files = [f for f in os.listdir(data_dir) if f.startswith('dataset_without_stage_')]
    
    if len(subset_files) == 0:
        raise FileNotFoundError(f"No subset files found in {data_dir}")
    
    print(f"Found {len(subset_files)} subset datasets\n")
    
    # Store results
    results = []
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    for subset_file in sorted(subset_files):
        # Extract removed stage from filename
        removed_stage = subset_file.replace('dataset_without_stage_', '').replace('.csv', '')
        
        print(f"\n{'='*60}")
        print(f"Testing: Stage {removed_stage} Removed")
        print(f"{'='*60}")
        
        # Load subset
        subset_path = os.path.join(data_dir, subset_file)
        sub_matrix, sub_genelist, sub_celllist, sub_stage_labels = loadscExpression(subset_path)
        
        print(f"Subset size: {len(sub_celllist)} cells (removed {len(full_celllist) - len(sub_celllist)})")
        print(f"Remaining stages: {sorted(np.unique(sub_stage_labels.values))}")
        
        # Run inference
        sub_pseudotime = run_inference_on_subset(
                model, sub_matrix, sub_genelist, sub_celllist,
                sub_stage_labels.values, args, device, k, n_clusters=5
            )
        
        # STEP 4: Compare with reference
        print(f"\nComparing with reference")
        
        # Get common cells
        common_cells = list(set(full_celllist) & set(sub_celllist))
        print(f"  Common cells: {len(common_cells)}")
        
        # Get indices for common cells
        ref_idx = [full_celllist.index(c) for c in common_cells]
        sub_idx = [sub_celllist.index(c) for c in common_cells]
        
        # 1. Compare pseudotime for common cells
        ref_pt_common = ref_pseudotime[ref_idx]
        sub_pt_common = sub_pseudotime[sub_idx]
        
        pt_corr, pt_pval = pearsonr(ref_pt_common, sub_pt_common)
        
        '''## NEWLY ADDED FOR TRAJECTORY ALIGN
        # Align clusters
        mapping = align_clusters_by_centers(ref_centers.drop(columns=["Pseudotime"], errors='ignore'),
                                            sub_centers.drop(columns=["Pseudotime"], errors='ignore'))

        # Remap subset clusters
        sub_clusters_aligned = np.array([mapping[c] for c in sub_clusters])

        # Recompute pseudotime & trajectory AFTER alignment
        sub_pseudotime, _ = calculate_pseudotime_custom(sub_embedding, sub_clusters_aligned, sub_stage_labels.values)
        sub_trajectory, sub_centers, sub_cluster_pt = calculate_trajectory_custom(sub_embedding,
                                                                                sub_clusters_aligned,
                                                                                sub_pseudotime)
        ### END NEWLY ADDED
        

        ## NEWLY ADDED CODE FOR SCATTER PLOT
        
        # Combine embedding, pseudotime, and aligned clusters
        df_plot = pd.DataFrame(sub_embedding)
        df_plot["Pseudotime"] = sub_pseudotime
        df_plot["Cluster"] = sub_clusters_aligned

        # PCA for 2D cell-level visualization
        #pca_cells = PCA(n_components=2)
        #cell_coords = pca_cells.fit_transform(sub_embedding)
        #df_plot["X"] = cell_coords[:, 0]
        #df_plot["Y"] = cell_coords[:, 1]

        # UMAP for 2D cell-level visualization
        umap_cells = umap.UMAP(n_components=2, random_state=42)
        cell_coords = umap_cells.fit_transform(sub_embedding)
        df_plot["X"] = cell_coords[:, 0]
        df_plot["Y"] = cell_coords[:, 1]


        # Compute centroid coordinates
        centroid_coords = (
            df_plot.groupby("Cluster")[["X", "Y"]]
            .mean()
            .to_dict("index")
        )

        # Save figure
        plt.figure(figsize=(9, 7))

        # 1️⃣ Cell scatter
        plt.scatter(
            df_plot["X"], df_plot["Y"],
            c=df_plot["Pseudotime"], cmap="viridis",
            s=8, alpha=0.7
        )

        # 2️⃣ MST edges using centroid coordinates
        for a, b in sub_trajectory.edges():
            x1, y1 = centroid_coords[a]["X"], centroid_coords[a]["Y"]
            x2, y2 = centroid_coords[b]["X"], centroid_coords[b]["Y"]
            plt.plot([x1, x2], [y1, y2], color="black", linewidth=2)

        # 3️⃣ Draw centroid nodes
        for cluster_id, xy in centroid_coords.items():
            plt.scatter(
                xy["X"], xy["Y"], c="red", s=120,
                edgecolors="black", zorder=10
            )
            plt.text(
                xy["X"], xy["Y"], str(cluster_id),
                ha="center", va="center",
                color="white", fontsize=10, zorder=11
            )

        plt.title(f"Subset Trajectory (Cells + Centroids + MST)\nRemoved Stage {removed_stage}")
        plt.colorbar(label="Pseudotime")
        plt.axis("off")

        # Save final plot
        scatter_path = os.path.join(
            args.output_dir,
            f"subset_scatter_centroid_stage_{removed_stage}.png"
        )
        plt.savefig(scatter_path, dpi=300, bbox_inches="tight")
        plt.close()

        ### END NEWLY ADDED


'''
        '''# 2. Compare trajectories using user's method
        traj_similarity = compare_trajectories_custom(ref_trajectory, sub_trajectory)
        
        # 3. Compare embedding distances (structural similarity)
        ref_emb_common = ref_embedding[ref_idx]
        sub_emb_common = sub_embedding[sub_idx]
        
        ref_dist_matrix = cdist(ref_emb_common, ref_emb_common, metric='euclidean')
        sub_dist_matrix = cdist(sub_emb_common, sub_emb_common, metric='euclidean')
        
        triu_idx = np.triu_indices(len(common_cells), k=1)
        ref_dist_flat = ref_dist_matrix[triu_idx]
        sub_dist_flat = sub_dist_matrix[triu_idx]
        
        struct_corr, struct_pval = pearsonr(ref_dist_flat, sub_dist_flat)
        
        # Save trajectory visualization
        viz_path = save_trajectory_comparison(
            ref_trajectory, sub_trajectory, ref_centers, sub_centers,
            ref_cluster_pt, sub_cluster_pt, removed_stage, args.output_dir
        )'''
        
        # Store results
        results.append({
            'Removed_Stage': removed_stage,
            'Subset_Cells': len(sub_celllist),
            'Common_Cells': len(common_cells),
            'Remaining_Stages': len(np.unique(sub_stage_labels.values)),
            'Pseudotime_Correlation': pt_corr,
            'Pseudotime_PValue': pt_pval,
            #'Trajectory_Similarity': traj_similarity,
            #'Structure_Correlation': struct_corr,
            #'Structure_PValue': struct_pval,
            #'Visualization': viz_path
        })
        
        print(f"  Pseudotime Correlation: {pt_corr:.4f} (p={pt_pval:.4e})")
        #print(f"  Structure Correlation: {struct_corr:.4f} (p={struct_pval:.4e})")
        #print(f"  Visualization: {viz_path}")
    
    '''# ===== STEP 5: Save and visualize results =====
    print("\n" + "="*60)
    print("STEP 5: Saving Summary Results")
    print("="*60)
    '''
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    # Add summary statistics
    summary = {
        #'Removed_Stage': 'MEAN',
        #'Subset_Cells': results_df['Subset_Cells'].mean(),
        #'Common_Cells': results_df['Common_Cells'].mean(),
        #'Remaining_Stages': results_df['Remaining_Stages'].mean(),
        'Pseudotime_Correlation': results_df['Pseudotime_Correlation'].mean(),
        #'Pseudotime_PValue': np.nan,
        #'Trajectory_Similarity': results_df['Trajectory_Similarity'].mean(),
        #'Structure_Correlation': results_df['Structure_Correlation'].mean(),
        #'Structure_PValue': np.nan,
        #'Visualization': 'N/A'
    }
    '''
    results_df = pd.concat([results_df, pd.DataFrame([summary])], ignore_index=True)
    
    # Save results
    results_path = os.path.join(args.output_dir, 'robustness_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"✓ Results saved to: {results_path}")
    
    # Create summary visualization
    import seaborn as sns
    
    plot_df = results_df[results_df['Removed_Stage'] != 'MEAN'].copy()
    
    # Summary bar chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    x = np.arange(len(plot_df))
    
    # Pseudotime
    axes[0].bar(x, plot_df['Pseudotime_Correlation'], alpha=0.8, color='skyblue')
    axes[0].axhline(y=summary['Pseudotime_Correlation'], color='red', linestyle='--', label='Mean')
    axes[0].set_ylabel('Pearson Correlation', fontsize=12)
    axes[0].set_xlabel('Removed Stage', fontsize=12)
    axes[0].set_title('Pseudotime Correlation', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plot_df['Removed_Stage'], rotation=45)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Trajectory
    axes[1].bar(x, plot_df['Trajectory_Similarity'], alpha=0.8, color='lightcoral')
    axes[1].axhline(y=summary['Trajectory_Similarity'], color='red', linestyle='--', label='Mean')
    axes[1].set_ylabel('Similarity Score', fontsize=12)
    axes[1].set_xlabel('Removed Stage', fontsize=12)
    axes[1].set_title('Trajectory Similarity', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plot_df['Removed_Stage'], rotation=45)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    # Structure
    axes[2].bar(x, plot_df['Structure_Correlation'], alpha=0.8, color='lightgreen')
    axes[2].axhline(y=summary['Structure_Correlation'], color='red', linestyle='--', label='Mean')
    axes[2].set_ylabel('Pearson Correlation', fontsize=12)
    axes[2].set_xlabel('Removed Stage', fontsize=12)
    axes[2].set_title('Structure Correlation', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(plot_df['Removed_Stage'], rotation=45)
    axes[2].legend()
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    summary_plot = os.path.join(args.output_dir, 'robustness_summary.png')
    plt.savefig(summary_plot, dpi=300, bbox_inches='tight')
    print(f"✓ Summary plot: {summary_plot}")
    plt.close()
    
    # Heatmap
    fig, ax = plt.subplots(figsize=(10, 4))
    heatmap_data = plot_df[['Pseudotime_Correlation', 'Trajectory_Similarity', 
                             'Structure_Correlation']].T
    heatmap_data.columns = plot_df['Removed_Stage']
    
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', center=0.8,
                vmin=0, vmax=1, cbar_kws={'label': 'Score'}, ax=ax)
    ax.set_ylabel('Metric', fontsize=12)
    ax.set_xlabel('Removed Stage', fontsize=12)
    ax.set_title('Robustness Heatmap', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    heatmap_path = os.path.join(args.output_dir, 'robustness_heatmap.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"✓ Heatmap: {heatmap_path}")
    plt.close()'''
    
    # STEP 6: Print summary 
    print(f"\nMean Pseudotime Correlation:  {summary['Pseudotime_Correlation']:.4f}")
    #print(f"Mean Structure Correlation:   {summary['Structure_Correlation']:.4f}")
    
    # Robustness interpretation
    mean_corr = summary['Pseudotime_Correlation']
    if mean_corr > 0.9:
        robustness = "EXCELLENT"
    elif mean_corr > 0.8:
        robustness = "VERY GOOD"
    elif mean_corr > 0.7:
        robustness = "GOOD"
    elif mean_corr > 0.6:
        robustness = "MODERATE"
    else:
        robustness = "POOR"
    
    print(f"\nOverall Robustness: {robustness}")
    print("="*60)
    
    #return results_df

