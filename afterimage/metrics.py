"""Pixel metrics on float RGB in [0, 1], with valid-window SSIM."""

import math

import numpy as np


def _box(image, size):
    summed = np.pad(image, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    return (summed[size:, size:] - summed[:-size, size:]
            - summed[size:, :-size] + summed[:-size, :-size]) / (size * size)


def measure(real, predicted):
    x, y = np.asarray(real, np.float64), np.asarray(predicted, np.float64)
    if x.shape != y.shape or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("Metrics require matching H × W × 3 RGB frames")
    diff = x - y
    mse = float(np.mean(diff ** 2))
    size = min(7, *x.shape[:2])
    mean_x, mean_y = _box(x, size), _box(y, size)
    vx = np.maximum(_box(x * x, size) - mean_x ** 2, 0)
    vy = np.maximum(_box(y * y, size) - mean_y ** 2, 0)
    cov = _box(x * y, size) - mean_x * mean_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    similarity = ((2 * mean_x * mean_y + c1) * (2 * cov + c2)
                  / ((mean_x ** 2 + mean_y ** 2 + c1) * (vx + vy + c2)))
    return dict(mse=mse, mae=float(np.mean(np.abs(diff))),
                ssim=float(np.clip(similarity.mean(), -1, 1)),
                psnr=-10 * math.log10(mse) if mse else None)


def error_image(real, predicted):
    """Mean absolute RGB error mapped through a fixed square-root display scale."""
    value = np.abs(real - predicted).mean(axis=2).clip(0, 1)
    return np.rint(np.sqrt(value[..., None]) * np.array([212, 167, 255])).astype(np.uint8)


def pixels(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
