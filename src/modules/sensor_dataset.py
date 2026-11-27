from typing import List, Tuple, Dict
from torch.utils.data import Dataset
import torch


class SensorDataset(Dataset):
    def __init__(self, imp_data: List[Tuple[int, dict, dict]]):

        self.ids = [w[0] for w in imp_data]

        # Make sure ids are a non-repeating sequence
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate window IDs")

        # Separate metadata and actual data
        self.label_map = {
            "idle": 0,
            "w_left": 1,
            "w_right": 2,
            "push": 3
        }

        self.features = [key for key in imp_data[0][1] if key != "label"]
        self.data = torch.tensor(
            [[row[key] for key in self.features]for _, row, _ in imp_data],
            dtype=torch.float32
        )

        self.targets = torch.tensor(
            [self.label_map[row["label"]] for _, row, _ in imp_data],
            dtype=torch.long
        )

        self.metadata = {window_id: metadata for window_id, _, metadata in imp_data}
        self.label_map = {
            "idle": 0,
            "w_left": 1,
            "w_right": 2,
            "push": 3
        }

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        if isinstance(idx, slice):
            indices = range(*idx.indices(len(self)))
            return self.__getitems__(indices)
        else:
            return self.data[idx], self.targets[idx]

    def __getitems__(self, indices: List[int]):
        return [self[i] for i in indices]

    def get_metadata(self, idx: int) -> Dict:
        return self.metadata[self.ids[idx]]
