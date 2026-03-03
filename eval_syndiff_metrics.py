import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import jarque_bera, kurtosis, skew
from metric_protocol import val_mae_np, val_psnr_np, val_ssim_np


def load_mat_data_fs(path: Path) -> np.ndarray:
    with h5py.File(str(path), "r") as f:
        arr = np.array(f["data_fs"])
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {path}, got {arr.shape}")
    return arr.astype(np.float32)


def load_syn_mat(path: Path, key: str) -> np.ndarray:
    with h5py.File(str(path), "r") as f:
        arr = np.array(f[key])
    # saved as [H, W, N]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {path}/{key}, got {arr.shape}")
    arr = np.transpose(arr, (2, 0, 1))
    return arr.astype(np.float32)


def load_syn_mat_optional(path: Path, key: str):
    with h5py.File(str(path), "r") as f:
        if key not in f:
            return None
        arr = np.array(f[key])
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {path}/{key}, got {arr.shape}")
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def _to_suv(x: np.ndarray, max_pixel: float) -> np.ndarray:
    # If data already appears to be in SUV scale (>1), keep it.
    # Otherwise treat it as normalized [0,1] and scale to SUV.
    return x * max_pixel if float(np.nanmax(x)) <= 1.0 + 1e-6 else x


def eval_case(pred_3d: np.ndarray, gt_3d: np.ndarray, max_pixel: float, mask_thresh: float, suv_thresh: float):
    # Align shapes by center-cropping to overlapping spatial area.
    if pred_3d.shape[1:] != gt_3d.shape[1:]:
        h = min(pred_3d.shape[1], gt_3d.shape[1])
        w = min(pred_3d.shape[2], gt_3d.shape[2])
        def _center_crop(x):
            y0 = (x.shape[1] - h) // 2
            x0 = (x.shape[2] - w) // 2
            return x[:, y0:y0 + h, x0:x0 + w]
        pred_3d = _center_crop(pred_3d)
        gt_3d = _center_crop(gt_3d)

    ssim_scores = []
    psnr_scores = []
    mae_scores = []

    depth = pred_3d.shape[0]
    for z in range(depth):
        pred_sl = pred_3d[z]
        gt_sl = gt_3d[z]
        use_mask = mask_thresh is not None and mask_thresh >= 0
        if use_mask:
            mask = gt_sl > mask_thresh
            if not np.any(mask):
                continue
            pred_for_metric = np.where(mask, pred_sl, 0.0).astype(np.float32)
            gt_for_metric = np.where(mask, gt_sl, 0.0).astype(np.float32)
        else:
            pred_for_metric = pred_sl.astype(np.float32)
            gt_for_metric = gt_sl.astype(np.float32)

        mae_scores.append(val_mae_np(gt_for_metric, pred_for_metric))
        psnr_scores.append(val_psnr_np(gt_for_metric, pred_for_metric))
        ssim_scores.append(val_ssim_np(gt_for_metric, pred_for_metric))

    if len(mae_scores) == 0:
        ssim_val, psnr_val, mae_val = 1.0, float("inf"), 0.0
    else:
        ssim_val = float(np.mean(ssim_scores)) if len(ssim_scores) > 0 else float("nan")
        psnr_val = float(np.mean(psnr_scores))
        mae_val = float(np.mean(mae_scores))

    pred_suv = _to_suv(pred_3d, max_pixel)
    gt_suv = _to_suv(gt_3d, max_pixel)
    suvmax_abs_error = float(abs(float(pred_suv.max()) - float(gt_suv.max())))
    pred_mask = pred_suv >= suv_thresh
    gt_mask = gt_suv >= suv_thresh
    denom = int(pred_mask.sum()) + int(gt_mask.sum())
    suv_dice = 1.0 if denom == 0 else float((2.0 * np.logical_and(pred_mask, gt_mask).sum()) / denom)

    return ssim_val, psnr_val, mae_val, suvmax_abs_error, suv_dice


def _distribution_report(pred_3d: np.ndarray, gt_3d: np.ndarray, mask_thresh: float, alpha: float):
    # Keep shape handling consistent with eval_case/eval_lpips.
    if pred_3d.shape[1:] != gt_3d.shape[1:]:
        h = min(pred_3d.shape[1], gt_3d.shape[1])
        w = min(pred_3d.shape[2], gt_3d.shape[2])

        def _center_crop(x):
            y0 = (x.shape[1] - h) // 2
            x0 = (x.shape[2] - w) // 2
            return x[:, y0:y0 + h, x0:x0 + w]

        pred_3d = _center_crop(pred_3d)
        gt_3d = _center_crop(gt_3d)

    # Evaluate distribution only on foreground to avoid background zeros dominating normality test.
    use_mask = mask_thresh is not None and mask_thresh >= 0
    mask = (gt_3d > mask_thresh) if use_mask else np.ones_like(gt_3d, dtype=bool)
    if not np.any(mask):
        return {
            "num_voxels": 0,
            "alpha": float(alpha),
            "pred": None,
            "gt": None,
        }

    pred_vals = pred_3d[mask].astype(np.float64)
    gt_vals = gt_3d[mask].astype(np.float64)

    def _stats(vals: np.ndarray):
        jb_stat, jb_p = jarque_bera(vals)
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "skew": float(skew(vals)),
            "kurtosis_fisher": float(kurtosis(vals, fisher=True)),
            "jb_stat": float(jb_stat),
            "jb_pvalue": float(jb_p),
            "normal_at_alpha": bool(jb_p >= alpha),
        }

    return {
        "num_voxels": int(mask.sum()),
        "alpha": float(alpha),
        "pred": _stats(pred_vals),
        "gt": _stats(gt_vals),
    }


@torch.no_grad()
def eval_lpips(pred_3d: np.ndarray, gt_3d: np.ndarray, device: torch.device, num_slices: int = 32) -> float:
    # Align shapes by center-cropping to overlapping spatial area.
    if pred_3d.shape[1:] != gt_3d.shape[1:]:
        h = min(pred_3d.shape[1], gt_3d.shape[1])
        w = min(pred_3d.shape[2], gt_3d.shape[2])
        def _center_crop(x):
            y0 = (x.shape[1] - h) // 2
            x0 = (x.shape[2] - w) // 2
            return x[:, y0:y0 + h, x0:x0 + w]
        pred_3d = _center_crop(pred_3d)
        gt_3d = _center_crop(gt_3d)

    import lpips

    model = lpips.LPIPS(net="vgg").to(device)
    model.eval()
    depth = pred_3d.shape[0]
    if num_slices <= 0 or num_slices >= depth:
        zs = list(range(depth))
    else:
        zs = np.linspace(0, depth - 1, num_slices).round().astype(int).tolist()
    vals = []
    for z in zs:
        p = torch.from_numpy(pred_3d[z]).to(device).unsqueeze(0)
        g = torch.from_numpy(gt_3d[z]).to(device).unsqueeze(0)
        p = (p - 0.5) * 2.0
        g = (g - 0.5) * 2.0
        p = p.expand(3, -1, -1).unsqueeze(0)
        g = g.expand(3, -1, -1).unsqueeze(0)
        vals.append(float(model(p, g).item()))
    return float(np.mean(vals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat_dir", type=str, required=True)
    parser.add_argument("--syn_mat", type=str, required=True)
    parser.add_argument("--target_contrast", type=str, default="PET")
    parser.add_argument("--max_pixel", type=float, default=20.0)
    parser.add_argument("--mask_thresh", type=float, default=-1.0,
                        help="set <0 to disable foreground masking (default: disabled)")
    parser.add_argument("--suv_thresh", type=float, default=2.5)
    parser.add_argument("--use_lpips", action="store_true")
    parser.add_argument("--lpips_slices", type=int, default=16)
    parser.add_argument("--manifest", type=str, default="")
    parser.add_argument("--output_json", type=str, default="")
    parser.add_argument("--normality_alpha", type=float, default=0.05)
    parser.add_argument("--legacy_clip_to_unit", action="store_true",
                        help="clip/normalize pred+gt to [0,1] before metrics (legacy behavior)")
    args = parser.parse_args()

    mat_dir = Path(args.mat_dir)
    syn_mat = Path(args.syn_mat)
    syn_key = f"images_{args.target_contrast}syn"
    pred = load_syn_mat(syn_mat, syn_key)
    gt_key = f"images_{args.target_contrast}gt"
    gt = load_syn_mat_optional(syn_mat, gt_key)
    if gt is None:
        gt = load_mat_data_fs(mat_dir / f"data_test_{args.target_contrast}.mat")
        print(f"[WARN] {gt_key} not found in syn_mat; falling back to raw mat_dir ground truth.")
    n = min(len(gt), len(pred))
    gt = gt[:n]
    pred = pred[:n]

    if args.legacy_clip_to_unit:
        # Backward-compatible mode.
        if float(np.nanmax(gt)) > 1.0 + 1e-6:
            gt = gt / max(args.max_pixel, 1e-8)
        if float(np.nanmax(pred)) > 1.0 + 1e-6:
            pred = pred / max(args.max_pixel, 1e-8)
        gt = np.clip(gt, 0.0, 1.0)
        pred = np.clip(pred, 0.0, 1.0)

    per_case = []
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        entries = manifest.get("phases", {}).get("test", [])
        for e in entries:
            s, t = int(e["start"]), int(e["end"])
            if s >= n:
                continue
            t = min(t, n)
            ssim_v, psnr_v, mae_v, suvmax_e, suv_dice = eval_case(pred[s:t], gt[s:t], args.max_pixel, args.mask_thresh, args.suv_thresh)
            item = {
                "case_id": e["route_id"],
                "ssim": ssim_v,
                "psnr": psnr_v,
                "mae": mae_v,
                "lpips": None,
                "suvmax_abs_error": suvmax_e,
                "suv_dice": suv_dice,
            }
            if args.use_lpips:
                device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                item["lpips"] = eval_lpips(pred[s:t], gt[s:t], device=device, num_slices=args.lpips_slices)
            per_case.append(item)
            print(f"[{item['case_id']}] SSIM={item['ssim']:.4f} PSNR={item['psnr']:.4f} MAE={item['mae']:.6f} SUVmaxAE={item['suvmax_abs_error']:.4f} SUVDice={item['suv_dice']:.4f}")
    else:
        # fallback: evaluate all as one case
        ssim_v, psnr_v, mae_v, suvmax_e, suv_dice = eval_case(pred, gt, args.max_pixel, args.mask_thresh, args.suv_thresh)
        per_case.append(
            {
                "case_id": "all",
                "ssim": ssim_v,
                "psnr": psnr_v,
                "mae": mae_v,
                "lpips": None,
                "suvmax_abs_error": suvmax_e,
                "suv_dice": suv_dice,
            }
        )

    keys = ["ssim", "psnr", "mae", "suvmax_abs_error", "suv_dice"]
    overall = {}
    for k in keys:
        arr = np.array([x[k] for x in per_case], dtype=np.float64)
        overall[f"mean_{k}"] = float(np.mean(arr))
        overall[f"std_{k}"] = float(np.std(arr))
        overall[f"var_{k}"] = float(np.var(arr))
    if any(x["lpips"] is not None for x in per_case):
        arr = np.array([x["lpips"] for x in per_case if x["lpips"] is not None], dtype=np.float64)
        overall["mean_lpips"] = float(np.mean(arr))
        overall["std_lpips"] = float(np.std(arr))
        overall["var_lpips"] = float(np.var(arr))
    else:
        overall["mean_lpips"] = None
        overall["std_lpips"] = None
        overall["var_lpips"] = None
    overall["distribution"] = _distribution_report(pred, gt, args.mask_thresh, args.normality_alpha)

    out = {"overall": overall, "per_case": per_case}
    print("\n=== Overall ===")
    print(json.dumps(overall, indent=2, ensure_ascii=False))
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()
