import numpy as np
import torch
import torch.nn.functional as F
import deepxde as dde


class PointSetDirectionBC(dde.icbc.PointSetBC):
    """Direction misfit: error = 1 - cosine_similarity((u,v)_pred, (u,v)_obs)."""

    def __init__(self, points, obs_uv, batch_size=None, shuffle=True):
        obs_uv = np.asarray(obs_uv, dtype=np.float64)
        super().__init__(
            points,
            np.zeros((len(obs_uv), 1)),   # dummy targets; error carries the misfit
            batch_size=batch_size,
            shuffle=shuffle,
        )
        self.obs_uv = obs_uv

    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        obs = torch.as_tensor(self.obs_uv, dtype=outputs.dtype, device=outputs.device)
        if self.batch_size is not None:
            obs = obs[self.batch_indices]
        pred = outputs[beg:end]                     # (N, 2): predicted u, v
        cos = F.cosine_similarity(pred, obs, dim=1)  # (N,)
        return (1.0 - cos).unsqueeze(1)              # (N, 1) as DeepXDE expects


class PointSetDirectionOperatorBC(dde.icbc.PointSetBC):
    """Direction misfit: error = 1 - cosine_similarity((u,v)_pred, (u,v)_obs)."""

    def __init__(self, points, obs_uv, func, batch_size=None, shuffle=True):
        obs_uv = np.asarray(obs_uv, dtype=np.float64)
        super().__init__(
            points,
            np.zeros((len(obs_uv), 1)),   # dummy targets; error carries the misfit
            batch_size=batch_size,
            shuffle=shuffle,
        )
        self.obs_uv = obs_uv
        self.func = func

    def __len__(self):
        """Returns the total number of points in the BC."""
        return int(self.points.shape[0]/2)

    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        obs = torch.as_tensor(self.obs_uv, dtype=outputs.dtype, device=outputs.device)
        # print(obs.shape, obs.shape[0]/2)
        obs_u = obs[:int(obs.shape[0]/2)]
        obs_v = obs[int(obs.shape[0]/2):]
        # print('obs1',obs.shape,obs)
        # print('obs1_u',obs_u.shape,obs)
        if self.batch_size is not None:
            # print('batch_indices',self.batch_indices.shape)
            obs_u = obs_u[self.batch_indices]
            obs_v = obs_v[self.batch_indices]
            obs_uv = torch.stack((obs_u,obs_v),axis=1)
        pred = self.func(inputs, outputs, X)[beg:end]                   # (N, 2): predicted u, v
        # print('obs2',obs_uv.shape,obs)
        # print('obs2_u',obs_u.shape,obs)
        # print('pred',pred.shape,pred)
        cos = F.cosine_similarity(pred, obs_uv, dim=1)  # (N,)
        return (1.0 - cos).unsqueeze(1)              # (N, 1) as DeepXDE expects