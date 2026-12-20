"""Read-only trajectory memory shared by both frozen forecasters.

The adapter has no trainable parameters. A triangle in action space supplies
the same weights for observations, prediction errors and all time samples.
"""
import numpy as np


def weights(actions, demo_actions):
    """Signed barycentric weights, with linear extrapolation outside the triangle."""
    a, b, c = np.moveaxis(demo_actions, -2, 0)
    cross = lambda x, y: x[..., 0]*y[..., 1]-x[..., 1]*y[..., 0]
    area = cross(b-a, c-a)[..., None]
    if np.any(abs(area) < 1e-8):
        raise ValueError("Collinear demonstration actions")
    rel = actions-a[..., None, :]
    v = cross(rel, (c-a)[..., None, :])/area
    w = cross((b-a)[..., None, :], rel)/area
    return np.stack((1-v-w, v, w), -1)


def retrieve(actions, demo_actions, values):
    """One clip broadcasts its residual. Three clips transfer action-dependent residuals."""
    count = demo_actions.shape[-2]
    if values.shape[-3] != count or count not in (1, 3):
        raise ValueError("Expected one or three clips")
    if count == 1:
        return np.broadcast_to(values, (*actions.shape[:-1], *values.shape[-2:]))
    coeff = weights(actions, demo_actions)
    return np.einsum("bai,bitd->batd", coeff, values)


def correct(predicted, actions, demo_actions, observed, expected):
    return predicted+retrieve(actions, demo_actions, observed-expected)


def replay_only(start, actions, demo_start, demo_actions, observed):
    offset = observed-demo_start[:, None, None, :]
    return start[:, None, None, :]+retrieve(actions, demo_actions, offset)
