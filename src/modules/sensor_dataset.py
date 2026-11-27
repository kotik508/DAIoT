from typing import List, Tuple
from torch.utils.data import Dataset
from torch import tensor, as_tensor, cat


class SensorDataset(Dataset):
    def __init__(self, imp_data: List[Tuple[int, dict, dict]]):

        # Make sure ids are a non-repeating sequence
        self.ids = [w[0] for w in imp_data]
        assert set(self.ids) == set(range(self.ids[0], self.ids[-1] + 1))

        # Separate metadata and actual data
        self.features = list(imp_data[0][1].keys())
        self.data = {dat[0]: dat[1] for dat in imp_data}
        self.metadata = {dat[0]: dat[2] for dat in imp_data}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        if isinstance(idx, slice):
            start = 0 if idx.start is None else idx.start
            end = len(self.ids) if idx.stop is None else idx.stop
            step = 1 if idx.step is None else idx.step
            indices = list(range(start, end, step))
            return self.__getitems__(indices)
        else:
            row = self.data[idx].copy()
            target = row.pop("label")
            feats = as_tensor(list(row.values()))
            return target, feats

    def __getitems__(self, indices: List[int]):
        targets = []
        features = []
        for i in indices:
            target, feature = self.__getitem__(i)
            targets.append(target)
            features.append(feature)
        return targets, features
