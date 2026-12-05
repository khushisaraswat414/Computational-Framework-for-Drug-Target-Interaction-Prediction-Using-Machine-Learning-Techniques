import torch
from torch_geometric.data import Dataset, Data
from rdkit import Chem
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

def seq_to_vec(seq: str):
    counts = [seq.count(a) for a in AMINO_ACIDS]
    total = len(seq) if len(seq) > 0 else 1
    freqs = [c / total for c in counts]
    return torch.tensor(freqs, dtype=torch.float)  # [20]

class DTIPairsDataset(Dataset):
    def __init__(self, csv_file):
        super().__init__()
        self.df = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = row["smiles"]
        seq = row["protein_seq"]
        label = int(row["label"])

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        atom_feats = [[atom.GetAtomicNum()] for atom in mol.GetAtoms()]
        x = torch.tensor(atom_feats, dtype=torch.float)   # [num_atoms, 1]

        edge_index = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_index += [[i, j], [j, i]]
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

        prot_vec = seq_to_vec(seq)  # [20]

        data = Data(
            x=x,
            edge_index=edge_index,
            y=torch.tensor(label, dtype=torch.long),
            protein=prot_vec,
        )
        return data
