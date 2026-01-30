import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import KFold
from model import AE
from graph_function import generateAdj
from util_function import scDataset, scDatasetInter, loadscExpression
from gae_embedding import GAEembedding
from train import train


# AE Training with Cross-Validation 
def train_ae_with_cv(matrix, args, device, phase_name="Feature AE", n_folds=10):
    print(f"\n{'='*60}")
    print(f"{phase_name} Training with {n_folds}-Fold Cross-Validation")
    print(f"{'='*60}")
    
    scData = scDataset(matrix)
    feature_dim = scData.features.shape[1]
    
    # CROSS-VALIDATION FOR EVALUATION 
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_train_losses = []
    cv_val_losses = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(scData.features)):
        print(f"\n--- CV Fold {fold_idx + 1}/{n_folds} ---")
        
        # Split data
        train_features = scData.features[train_idx]
        val_features = scData.features[val_idx]
        
        # Convert to tensors properly (use clone if already tensor)
        if isinstance(train_features, torch.Tensor):
            train_tensor = train_features.clone().detach().to(device)
            val_tensor = val_features.clone().detach().to(device)
        else:
            train_tensor = torch.tensor(train_features, dtype=torch.float32).to(device)
            val_tensor = torch.tensor(val_features, dtype=torch.float32).to(device)
        
        # Create datasets with tensor inputs
        train_dataset = scDatasetInter(train_tensor)
        val_dataset = scDatasetInter(val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        
        # Initialize model for this fold
        fold_model = AE(dim=feature_dim).to(device)
        fold_optimizer = torch.optim.Adam(fold_model.parameters(), lr=args.lr)
        
        # Train on this fold
        fold_train_losses = []
        fold_val_losses = []
        
        for epoch in range(1, args.pretrain_epochs + 1):
            # Training
            fold_model.train()
            train_loss = 0
            n_batches = 0
            for batch_idx, (batch_data, _) in enumerate(train_loader):
                fold_optimizer.zero_grad()
                recon, z = fold_model(batch_data)
                loss = nn.MSELoss()(recon, batch_data)
                loss.backward()
                fold_optimizer.step()
                train_loss += loss.item()
                n_batches += 1
            
            fold_train_losses.append(train_loss / n_batches if n_batches > 0 else 0)
            
            # Validation
            fold_model.eval()
            val_loss = 0
            n_val_batches = 0
            with torch.no_grad():
                for batch_idx, (batch_data, _) in enumerate(val_loader):
                    recon, z = fold_model(batch_data)
                    loss = nn.MSELoss()(recon, batch_data)
                    val_loss += loss.item()
                    n_val_batches += 1
            
            fold_val_losses.append(val_loss / n_val_batches if n_val_batches > 0 else 0)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss = {fold_train_losses[-1]:.6f}, "
                      f"Val Loss = {fold_val_losses[-1]:.6f}")
        
        # Store final losses for this fold
        cv_train_losses.append(fold_train_losses[-1])
        cv_val_losses.append(fold_val_losses[-1])
        
        '''print(f"Fold {fold_idx + 1} Final - Train Loss: {cv_train_losses[-1]:.6f}, "
              f"Val Loss: {cv_val_losses[-1]:.6f}")'''
    
    # Print CV summary
    print(f"\n{'='*60}")
    print(f"Cross-Validation Summary for {phase_name}")
    print(f"{'='*60}")
    print(f"Average Train Loss: {np.mean(cv_train_losses):.6f} ± {np.std(cv_train_losses):.6f}")
    print(f"Average Val Loss: {np.mean(cv_val_losses):.6f} ± {np.std(cv_val_losses):.6f}")
    print(f"{'='*60}\n")
    
    cv_losses = {
        'train_losses': cv_train_losses,
        'val_losses': cv_val_losses,
        'mean_train_loss': np.mean(cv_train_losses),
        'std_train_loss': np.std(cv_train_losses),
        'mean_val_loss': np.mean(cv_val_losses),
        'std_val_loss': np.std(cv_val_losses)
    }
    
    # ===== TRAIN FINAL MODEL ON FULL DATA =====
    print(f"Training final {phase_name} model on full dataset...")
    train_loader = DataLoader(scData, batch_size=args.batch_size, shuffle=False)
    
    model = AE(dim=feature_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    for epoch in range(1, args.pretrain_epochs + 1):
        recon, original, z = train(epoch, model, train_loader, optimizer, device, EMFlag=False)
    
    zOut = z.detach().cpu().numpy()
    print(f"{phase_name} training completed on full data.")
    
    return model, zOut, cv_losses


def scgnn(args, input, k, n_clusters, outputDir):
    # Set seeds 
    import torch, numpy as np, random
    SEED = args.seed

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Get the path of the dataset
    if not os.path.isabs(input):
        input = os.path.abspath(input)

    if not os.path.exists(input):
        raise FileNotFoundError(f"Cannot find input file: {input}")
    

    matrix, genelist, celllist, stage_labels = loadscExpression(input)
    print("Matrix shape:", matrix.shape)
    print("Number of cells:", len(celllist))
    print("Number of genes:", len(genelist))
    
    # Feature Audoencoder Pretraining
    print("\n=== Phase 1: Feature Autoencoder Pretraining with CV ===")
    model, zOut, cv_losses_pretrain = train_ae_with_cv(
        matrix, args, device, 
        phase_name="Feature AE Pretraining",
        n_folds=args.n_folds
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # ---------- PHASE 2: Build kNN Graph and Initial Graph AE ----------
    print("\n=== Phase 2: kNN Graph Construction and Initial GAE ===")
    adj, edgeList = generateAdj(zOut, graphType='KNNgraphML', para=f'{args.knn_distance}:{k}')
    zOut = GAEembedding(zOut > np.mean(zOut, axis=0), adj, args)
    print("Initial Graph AE embedding done.")
    
    # Store all CV results =====
    all_cv_results = {
        'pretrain': cv_losses_pretrain,
        'em_iterations': []
    }
    
    # ---------- PHASE 3: EM LOOP (Cluster + GAE + Cluster AE) ----------
    print("\n=== Phase 3: EM Iterations ===")
    listResultOld = np.ones(zOut.shape[0])
    scData = scDataset(matrix)
    
    for bigepoch in range(args.EM_iteration):
        print(f"\n{'='*60}")
        print(f"EM Iteration {bigepoch+1}/{args.EM_iteration}")
        print(f"{'='*60}")
        
        # 1. Cell Clustering using K-means
        clustering = KMeans(n_clusters=n_clusters, random_state=0).fit(zOut)
        listResult = clustering.predict(zOut)
        print(f"Total Cluster Number: {len(set(listResult))}")
        
        if len(set(listResult)) <= 1:
            print("Too few clusters, stopping.")
            break

        # 2. Cluster AE Retraining with CV 
        print("\n--- Step 2: Cluster-specific AE Retraining with CV ---")
        reconNew = np.zeros_like(scData.features)
        cluster_cv_results = {}
        
        # Loop over the clusters
        for cluster_id in np.unique(listResult):
            cluster_indices = np.where(listResult == cluster_id)[0]
            cluster_features = scData.features[cluster_indices]
            
            print(f"\nCluster {cluster_id}: {len(cluster_indices)} cells")
            
            # Only do CV if cluster has enough samples
            if len(cluster_indices) >= args.n_folds:
                # Cross-validation for this cluster
                kfold = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
                cluster_train_losses = []
                cluster_val_losses = []
                
                for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(cluster_features)):
                    train_features = cluster_features[train_idx]
                    val_features = cluster_features[val_idx]
                    
                    # Convert to tensors properly
                    if isinstance(train_features, torch.Tensor):
                        train_tensor = train_features.clone().detach().to(device)
                        val_tensor = val_features.clone().detach().to(device)
                    else:
                        train_tensor = torch.tensor(train_features, dtype=torch.float32).to(device)
                        val_tensor = torch.tensor(val_features, dtype=torch.float32).to(device)
                    
                    scDataInter = scDatasetInter(train_tensor)
                    train_loader = DataLoader(scDataInter, batch_size=args.batch_size, shuffle=False)
                    
                    for epoch in range(1, args.cluster_epochs + 1):
                        reconCluster, originalCluster, zCluster = train(epoch, model, train_loader, 
                                                                        optimizer, device, EMFlag=True)
                    
                    # Compute losses
                    train_loss = nn.MSELoss()(reconCluster, originalCluster).item()
                    
                    model.eval()
                    with torch.no_grad():
                        val_recon, val_z = model(val_tensor)
                        val_loss = nn.MSELoss()(val_recon, val_tensor).item()
                    model.train()
                    
                    cluster_train_losses.append(train_loss)
                    cluster_val_losses.append(val_loss)
                
                cluster_cv_results[cluster_id] = {
                    'train_loss': np.mean(cluster_train_losses),
                    'val_loss': np.mean(cluster_val_losses)
                }
                print(f"  CV Results - Train Loss: {cluster_cv_results[cluster_id]['train_loss']:.6f}, "
                      f"Val Loss: {cluster_cv_results[cluster_id]['val_loss']:.6f}")
            else:
                print(f"  Cluster too small for CV, training on full cluster data")
            
            # Train on full cluster data for final reconstruction
            reconUsage = torch.tensor(cluster_features, dtype=torch.float32).to(device)
            scDataInter = scDatasetInter(reconUsage)
            train_loader = DataLoader(scDataInter, batch_size=args.batch_size, shuffle=False)
            
            for epoch in range(1, args.cluster_epochs + 1):
                reconCluster, originalCluster, zCluster = train(epoch, model, train_loader, 
                                                                optimizer, device, EMFlag=True)
            
            reconNew[cluster_indices, :] = reconCluster.detach().cpu().numpy()
        
        recon = torch.tensor(reconNew, dtype=torch.float32).to(device)
        print("\nCluster AE retraining with CV done.")
        
        # 3. Feature AE retraining with CV 
        print("\n--- Step 3: Feature AE Retraining with CV ---")
        
        # Cross-validation for global update
        kfold = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
        global_train_losses = []
        global_val_losses = []
        
        recon_np = recon.detach().cpu().numpy()
        
        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(recon_np)):
            train_features = recon_np[train_idx]
            val_features = recon_np[val_idx]
            
            # Convert to tensors properly
            if isinstance(train_features, torch.Tensor):
                train_tensor = train_features.clone().detach().to(device)
                val_tensor = val_features.clone().detach().to(device)
            else:
                train_tensor = torch.tensor(train_features, dtype=torch.float32).to(device)
                val_tensor = torch.tensor(val_features, dtype=torch.float32).to(device)
            
            scDataInter = scDatasetInter(train_tensor)
            train_loader = DataLoader(scDataInter, batch_size=args.batch_size, shuffle=False)
            
            for epoch in range(1, args.EM_epochs + 1):
                recon_train, original_train, z_train = train(epoch, model, train_loader, 
                                                             optimizer, device, EMFlag=True)
            
            # Compute losses
            train_loss = nn.MSELoss()(recon_train, original_train).item()
            
            model.eval()
            with torch.no_grad():
                val_recon, val_z = model(val_tensor)
                val_loss = nn.MSELoss()(val_recon, val_tensor).item()
            model.train()
            
            global_train_losses.append(train_loss)
            global_val_losses.append(val_loss)
        
        global_cv_results = {
            'train_loss': np.mean(global_train_losses),
            'val_loss': np.mean(global_val_losses)
        }
        
        print(f"Global AE CV Results - Train Loss: {global_cv_results['train_loss']:.6f}, "
              f"Val Loss: {global_cv_results['val_loss']:.6f}")
        
        # Train on full data for final update
        scDataInter = scDatasetInter(recon)
        train_loader = DataLoader(scDataInter, batch_size=args.batch_size, shuffle=False)
        
        for epoch in range(1, args.EM_epochs + 1):
            recon, original, z = train(epoch, model, train_loader, optimizer, device, EMFlag=True)
        
        zOut = z.detach().cpu().numpy()
        print("Global Feature AE retraining with CV done.")
        
        # Store EM iteration CV results 
        all_cv_results['em_iterations'].append({
            'iteration': bigepoch + 1,
            'cluster_cv': cluster_cv_results,
            'global_cv': global_cv_results
        })      
        
        
        # 4. Update GAE embedding
        adj, edgeList = generateAdj(zOut, graphType='KNNgraphML', para=f'{args.knn_distance}:{k}')
        zOut = GAEembedding(zOut > np.mean(zOut, axis=0), adj, args)
        print("GAE embedding updated.")
        
        # 5. Check convergence
        ari = adjusted_rand_score(listResultOld, listResult)
        print(f"Celltype similarity (ARI): {ari:.4f}")
        
        if ari > args.converge_celltyperatio:
            print("Converged!")
            break
        
        listResultOld = listResult
        


    # ---------- SAVE TRAINED MODEL ----------
    print("\n=== Saving Trained Model ===")
    os.makedirs(outputDir, exist_ok=True)
    model_save_path = os.path.join(outputDir, "trained_model.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_embedding': zOut,
        'cluster_labels': listResult,
        'hyperparameters': {
            'seed': args.seed,
            'pretrain_epochs': args.pretrain_epochs,
            'EM_iteration': args.EM_iteration,
            'lr': args.lr,
            'k': k,
            'knn_distance': args.knn_distance,
            'n_clusters': n_clusters
        }
    }, model_save_path)
    print(f"Trained model saved to: {model_save_path}")


    # ---------- PHASE 4: Output ----------
    print("\n=== Phase 4: Output Results ===")
    reconOut = recon.detach().cpu().numpy()
    
    
    #pd.DataFrame(reconOut, index=celllist, columns=genelist).to_csv(outputDir + "reconstructed_matrix.csv")
    #pd.DataFrame(edgeList, columns=["NodeA", "NodeB", "Weights"]).to_csv(outputDir+'knn_graph_edge_list.csv', index=False)
    pd.DataFrame(zOut, index=celllist).to_csv(outputDir + "final_embedding.csv")
    pd.DataFrame(listResult, index=celllist, columns=["Celltype"]).to_csv(outputDir + "cluster_results.csv")
    
    '''# Save CV results 
    cv_summary = []
    
    # Pretrain CV
    cv_summary.append({
        'Phase': 'Pretrain',
        'Iteration': 0,
        'Cluster': 'All',
        'Train_Loss': all_cv_results['pretrain']['mean_train_loss'],
        'Train_Loss_Std': all_cv_results['pretrain']['std_train_loss'],
        'Val_Loss': all_cv_results['pretrain']['mean_val_loss'],
        'Val_Loss_Std': all_cv_results['pretrain']['std_val_loss']
    })
    
    # EM iterations CV
    for em_result in all_cv_results['em_iterations']:
        iteration = em_result['iteration']
        
        # Cluster-specific results
        for cluster_id, losses in em_result['cluster_cv'].items():
            cv_summary.append({
                'Phase': 'EM_Cluster',
                'Iteration': iteration,
                'Cluster': cluster_id,
                'Train_Loss': losses['train_loss'],
                'Train_Loss_Std': np.nan,
                'Val_Loss': losses['val_loss'],
                'Val_Loss_Std': np.nan
            })
        
        # Global results
        cv_summary.append({
            'Phase': 'EM_Global',
            'Iteration': iteration,
            'Cluster': 'All',
            'Train_Loss': em_result['global_cv']['train_loss'],
            'Train_Loss_Std': np.nan,
            'Val_Loss': em_result['global_cv']['val_loss'],
            'Val_Loss_Std': np.nan
        })
    
    cv_df = pd.DataFrame(cv_summary)
    cv_df.to_csv(outputDir + "ae_cv_results.csv", index=False)
    print(f"Cross-validation results saved to {outputDir}ae_cv_results.csv")
    # ================================'''
    
    print(f"--- scGNN finished in {time.time()-start_time:.2f}s ---")

