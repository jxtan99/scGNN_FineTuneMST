import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import optim
import torch.nn.functional as F
from tqdm import tqdm

from gae.model import GCNModelVAE, GCNModelAE
from gae.optimizer import loss_function
from gae.utils import mask_test_edges, preprocess_graph, get_roc_score

# Ref codes from https://github.com/MysteryVaibhav/RWR-GAE
def GAEembedding(z, adj, args):
    """
    Run Graph Autoencoder (GAE or VGAE) embedding for clustering.
    
    Parameters:
        z (np.ndarray): Feature matrix from Feature AE or Cluster AE (cells × features)
        adj (scipy.sparse matrix): Adjacency matrix between cells
        args: hyperparameter object (must include GAEhidden1, GAEhidden2, GAElr, GAEdropout, GAEmodel, GAEepochs)

    Returns:
        hidden_emb (np.ndarray): Low-dimensional embedding of cells learned by GAE
    """
    features = torch.FloatTensor(z)
    n_nodes, feat_dim = features.shape

    # Clean adjacency
    adj_orig = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj_orig.eliminate_zeros()

    # Train/validation/test split
    adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false = mask_test_edges(adj)
    adj = adj_train

    # Normalize graph and prepare label
    adj_norm = preprocess_graph(adj)
    adj_label = torch.FloatTensor((adj_train + sp.eye(adj_train.shape[0])).toarray())

    pos_weight = float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()
    norm = adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2)

    # Choose model (VAE or AE)
    #if args.GAEmodel == 'gcn_vae':
    #    model = GCNModelVAE(feat_dim, args.GAEhidden1, args.GAEhidden2, args.GAEdropout)
    #else:
    #    model = GCNModelAE(feat_dim, args.GAEhidden1, args.GAEhidden2, args.GAEdropout)

    model = GCNModelAE(feat_dim, 32, 16, 0.)

    if getattr(args, 'precisionModel', 'Float') == 'Double':
        model = model.double()

    optimizer = optim.Adam(model.parameters(), lr=args.GAElr)

    hidden_emb = None
    for epoch in tqdm(range(args.GAEepochs), desc="Training GAE"):
        t = time.time()
        model.train()
        optimizer.zero_grad()
        z_out, mu, logvar = model(features, adj_norm)
        loss = loss_function(
            preds=model.dc(z_out),
            labels=adj_label,
            mu=mu,
            logvar=logvar,
            n_nodes=n_nodes,
            norm=norm,
            pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()

        hidden_emb = mu.data.numpy()
        tqdm.write(f"Epoch {epoch+1}: loss={loss.item():.5f}, time={time.time()-t:.3f}s")

    print("GAE training finished.")
    roc_score, ap_score = get_roc_score(hidden_emb, adj_orig, test_edges, test_edges_false)
    print(f"Test ROC: {roc_score:.4f}, AP: {ap_score:.4f}")

    return hidden_emb
