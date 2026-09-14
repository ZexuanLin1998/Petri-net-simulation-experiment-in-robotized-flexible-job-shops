import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data.dataset import TensorDataset


class PNDataset(TensorDataset):
    def __init__(
        self, 
        place_features, 
        labels, 
        C_pre, 
        C_post, 
        delay
    ):
        super().__init__(torch.Tensor(place_features), torch.Tensor(labels))
        self.C_pre = C_pre
        self.C_post = C_post
        self.C_stack = np.zeros((2,) + C_pre.shape)
        self.C_stack[0] = C_pre
        self.C_stack[1] = C_post
        self.C_t_stack = self.C_stack.transpose([0, 2, 1]).copy()  

        self.C_pre = torch.Tensor(C_pre)
        self.C_post = torch.Tensor(C_post)
        self.C_stack = torch.Tensor(self.C_stack)
        self.C_t_stack = torch.Tensor(self.C_t_stack)

    @classmethod
    def load_and_process(
        cls, 
        path, 
        label_type, 
        obs_parser=lambda x: x
    ):
        path = Path(path)
        C_pre = np.loadtxt(str(path / "C_pre.csv"), dtype=int, delimiter=',')
        C_post = np.loadtxt(str(path / "C_post.csv"), dtype=int, delimiter=',')
        places_info = pd.read_csv(path / "places_info.csv", index_col=0)

        m = np.loadtxt(str(path / "m.csv"), dtype=int, delimiter=',')
        m_target = places_info["m_target"].values
        x = np.loadtxt(str(path / "x.csv"), dtype=int, delimiter=',')
        delay = places_info["delay"].values
        obs = np.zeros(m.shape + (4,))
        obs[:, :, 0] = m
        obs[:, :, 1] = m_target
        obs[:, :, 2] = x
        obs[:, :, 3] = delay

        if label_type == "Q":
            labels = np.loadtxt(str(path / "Q.csv"), dtype=float, delimiter=',')
        elif label_type == "h":
            labels = np.loadtxt(str(path / "h.csv"), dtype=float, delimiter=',')
        else:
            labels = np.loadtxt(str(path / "p.csv"), dtype=float, delimiter=',')
        return cls(obs_parser(obs), labels, C_pre, C_post, delay)


    def save(self, path):
        path = Path(path)
        if not path.exists():
            path.mkdir(parents=True)
        torch.save(obj=self, f=Path(path) / "dataset")
