import json

import h5py
import numpy as np
import torch.utils.data


def _load_zstats(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "ct_mean": float(data.get("ct", {}).get("mean", 0.0)),
        "ct_std": max(float(data.get("ct", {}).get("std", 1.0)), 1e-8),
        "pet_mean": float(data.get("pet", {}).get("mean", 0.0)),
        "pet_std": max(float(data.get("pet", {}).get("std", 1.0)), 1e-8),
    }


def _is_pet(contrast_name: str) -> bool:
    return str(contrast_name).strip().lower() == "pet"


def _apply_zscore_masked(data, mean, std, thresh, clip):
    mask = data > thresh
    out = np.zeros_like(data, dtype=np.float32)
    out[mask] = (data[mask] - mean) / std
    if clip is not None and clip > 0:
        np.clip(out, -clip, clip, out=out)
    return out


def CreateDatasetSynthesis(
    phase,
    input_path,
    contrast1='T1',
    contrast2='T2',
    use_zscore=False,
    zscore_stats_path="",
    zscore_thresh=1e-6,
    zscore_clip=6.0,
):

    target_file = input_path + "/data_{}_{}.mat".format(phase, contrast1)
    data_fs_s1 = LoadDataSet(target_file, Norm=not use_zscore)
    
    target_file = input_path + "/data_{}_{}.mat".format(phase, contrast2)
    data_fs_s2 = LoadDataSet(target_file, Norm=not use_zscore)

    if use_zscore:
        if not zscore_stats_path:
            raise ValueError("use_zscore=True requires zscore_stats_path")
        z = _load_zstats(zscore_stats_path)
        if _is_pet(contrast1):
            data_fs_s1 = _apply_zscore_masked(data_fs_s1, z["pet_mean"], z["pet_std"], zscore_thresh, zscore_clip)
        else:
            data_fs_s1 = _apply_zscore_masked(data_fs_s1, z["ct_mean"], z["ct_std"], zscore_thresh, zscore_clip)
        if _is_pet(contrast2):
            data_fs_s2 = _apply_zscore_masked(data_fs_s2, z["pet_mean"], z["pet_std"], zscore_thresh, zscore_clip)
        else:
            data_fs_s2 = _apply_zscore_masked(data_fs_s2, z["ct_mean"], z["ct_std"], zscore_thresh, zscore_clip)

    dataset=torch.utils.data.TensorDataset(torch.from_numpy(data_fs_s1),torch.from_numpy(data_fs_s2))
    return dataset 



#Dataset loading from load_dir and converintg to 256x256 
def LoadDataSet(load_dir, variable = 'data_fs', padding = True, Norm = True):
    f = h5py.File(load_dir,'r') 
    if np.array(f[variable]).ndim==3:
        data=np.expand_dims(np.transpose(np.array(f[variable]),(0,2,1)),axis=1)
    else:
        data=np.transpose(np.array(f[variable]),(1,0,3,2))
    data=data.astype(np.float32) 
    if padding:
        pad_x=int((256-data.shape[2])/2)
        pad_y=int((256-data.shape[3])/2)
        print('padding in x-y with:'+str(pad_x)+'-'+str(pad_y))
        data=np.pad(data,((0,0),(0,0),(pad_x,pad_x),(pad_y,pad_y)))   
    if Norm:    
        data=(data-0.5)/0.5      
    return data
