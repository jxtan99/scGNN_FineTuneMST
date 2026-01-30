import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


def loadscExpression(csvFilename, sparseMode=False):
    """
    Load single-cell expression matrix.
    Expected: rows = cells, columns = genes.
    """

    print("Loading expression (cells x genes)...")
    matrix = pd.read_csv(csvFilename, index_col=0)
    
    # Drop non-numeric columns like Stage
    if 'Stage' in matrix.columns:
        stage_labels = matrix['Stage'].copy()
        matrix = matrix.drop(columns=['Stage'])

    celllist = matrix.index.tolist()
    genelist = matrix.columns.tolist()
    matrix = matrix.to_numpy().astype(float)

    return matrix, genelist, celllist, stage_labels 



class scDataset(Dataset):
    """
    Dataset wrapper for single-cell expression matrix (rows = cells, columns = genes).
    """
    def __init__(self, data, transform=None):
        self.features = torch.tensor(data, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        sample = self.features[idx, :]
        if self.transform:
            sample = self.transform(sample)
        return sample, idx

class scDatasetInter(Dataset):
    def __init__(self, features, transform=None):
        """
        Internal scData
        Args:
            construct dataset from features
        """
        self.features = features
        # Now lines are cells, and cols are genes
        # self.features = self.features.transpose()
        self.transform = transform

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.features[idx, :]

        # transform after get the data
        if self.transform:
            sample = self.transform(sample)

        return sample, idx


def generateCelltypeRegu(listResult):
    """
    Generate a simple cell type regularization matrix based on cluster assignments.
    """
    n = len(listResult)
    celltypesample = np.zeros((n, n))
    cluster_dict = {}

    for idx, cluster_id in enumerate(listResult):
        cluster_dict.setdefault(cluster_id, []).append(idx)

    for members in cluster_dict.values():
        for i in members:
            for j in members:
                celltypesample[i, j] = 1.0

    return celltypesample
