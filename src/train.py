import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset

data = pd.read_pickle("data/featured_data.pkl")

data = Dataset(data)