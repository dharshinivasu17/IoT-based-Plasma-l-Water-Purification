import pandas as pd
import torch
from torch.utils.data import Dataset

class WastewaterDataset(Dataset):
    def __init__(self, file_path):
        # Load dataset
        df = pd.read_csv(file_path)

        print("Loaded dataset shape:", df.shape)

        # Split features and target
        self.X = df.drop("efficiency", axis=1).values
        self.y = df["efficiency"].values

        # Convert to tensors
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]