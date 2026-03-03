import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import zoom as scipy_zoom


def _route_id(x: str) -> str:
    return re.sub(r"__(t1|t2)$", "", str(x))


def _load_npz_slices(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as f:
        if "slices" in f:
            arr = f["slices"]
        else:
            arr = f["arr_0"]
    return arr.astype(np.float32)


def _resize_slice(img: np.ndarray, image_size: int) -> np.ndarray:
    if img.shape[0] == image_size and img.shape[1] == image_size:
        return img
    zoom_h = image_size / img.shape[0]
    zoom_w = image_size / img.shape[1]
    return scipy_zoom(img, (zoom_h, zoom_w), order=1)


def _clip_ct_raw(ct: np.ndarray, ct_min: float = -1024.0, ct_max: float = 1023.0) -> np.ndarray:
    ct = np.clip(ct, ct_min, ct_max)
    return ct.astype(np.float32)


def _clip_pet_raw(pet: np.ndarray, pet_max: float = 20.0) -> np.ndarray:
    pet = np.clip(pet, 0.0, pet_max)
    return pet.astype(np.float32)


def _collect_pair(
    route: str,
    ct_dir: Path,
    pet_dir: Path,
    image_size: int,
    pet_max: float,
    resize_only: bool = False,
):
    ct_path = ct_dir / f"{route}__t1_ct.npz"
    pet_path = pet_dir / f"{route}__t2_pet.npz"
    if not ct_path.exists() or not pet_path.exists():
        return None, None

    ct = _load_npz_slices(ct_path)
    pet = _load_npz_slices(pet_path)
    n = min(len(ct), len(pet))
    if n == 0:
        return None, None

    ct = ct[:n]
    pet = pet[:n]
    if not resize_only:
        ct = _clip_ct_raw(ct)
        pet = _clip_pet_raw(pet, pet_max=pet_max)

    out_ct = np.zeros((n, image_size, image_size), dtype=np.float32)
    out_pet = np.zeros((n, image_size, image_size), dtype=np.float32)
    for i in range(n):
        out_ct[i] = _resize_slice(ct[i], image_size)
        out_pet[i] = _resize_slice(pet[i], image_size)
    return out_ct, out_pet


def _save_mat(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        f.create_dataset("data_fs", data=arr, compression="gzip")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True, type=str, help="Path containing slices_ct and slices_pet")
    parser.add_argument("--split_json", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str, help="SynDiff input_path for .mat files")
    parser.add_argument("--contrast1", default="CT", type=str)
    parser.add_argument("--contrast2", default="PET", type=str)
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--pet_max", default=20.0, type=float)
    parser.add_argument(
        "--resize_only",
        action="store_true",
        help="Only resize slices; do not clip CT/PET values.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    ct_dir = data_root / "slices_ct"
    pet_dir = data_root / "slices_pet"
    if not ct_dir.exists() or not pet_dir.exists():
        raise FileNotFoundError(f"slices_ct/slices_pet not found under {data_root}")

    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)

    manifest = {}
    for phase in ("train", "val", "test"):
        ids = [_route_id(x) for x in split.get(phase, [])]
        cts = []
        pets = []
        entries = []
        start_idx = 0
        for rid in ids:
            ct, pet = _collect_pair(
                rid,
                ct_dir,
                pet_dir,
                args.image_size,
                args.pet_max,
                resize_only=args.resize_only,
            )
            if ct is None:
                continue
            n = int(ct.shape[0])
            entries.append(
                {
                    "route_id": rid,
                    "start": start_idx,
                    "end": start_idx + n,
                    "num_slices": n,
                }
            )
            start_idx += n
            cts.append(ct)
            pets.append(pet)
        if len(cts) > 0:
            ct_all = np.concatenate(cts, axis=0)
            pet_all = np.concatenate(pets, axis=0)
            _save_mat(out_dir / f"data_{phase}_{args.contrast1}.mat", ct_all)
            _save_mat(out_dir / f"data_{phase}_{args.contrast2}.mat", pet_all)
            print(f"{phase}: {ct_all.shape[0]} slices")
            manifest[phase] = entries
        else:
            print(f"{phase}: 0 slices (skipped)")
            manifest[phase] = []

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "contrast1": args.contrast1,
                "contrast2": args.contrast2,
                "phases": manifest,
                "preprocess": {
                    "image_size": int(args.image_size),
                    "resize_only": bool(args.resize_only),
                    "ct_clip": None if args.resize_only else [-1024.0, 1023.0],
                    "pet_clip": None if args.resize_only else [0.0, float(args.pet_max)],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved .mat dataset to: {out_dir}")


if __name__ == "__main__":
    main()
