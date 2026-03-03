import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def val_postprocess_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    y = (x + 1.0) / 2.0
    return y / (float(np.mean(y)) + eps)


def _to_2d(x: np.ndarray) -> np.ndarray:
    y = np.squeeze(x)
    if y.ndim != 2:
        raise ValueError(f"Expected 2D after squeeze, got shape={y.shape}")
    return y.astype(np.float32)


def val_psnr_np(real_np: np.ndarray, fake_np: np.ndarray) -> float:
    data_range = max(float(np.max(real_np) - np.min(real_np)), 1e-8)
    return float(psnr(real_np, fake_np, data_range=data_range))


def val_ssim_np(real_np: np.ndarray, fake_np: np.ndarray) -> float:
    r2 = _to_2d(real_np)
    f2 = _to_2d(fake_np)
    dr = max(float(max(f2.max(), r2.max()) - min(f2.min(), r2.min())), 1e-8)
    return float(ssim(r2, f2, data_range=dr))


def val_mae_np(real_np: np.ndarray, fake_np: np.ndarray) -> float:
    return float(np.mean(np.abs(fake_np - real_np)))
