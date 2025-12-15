# train_senti_cnet_seg.py
# Senti-CNet (Objective-2) for pixel-wise crop mapping with S1+S2 fusion.
# Implements: MSFM (3D→2D), Axial Blocks, STFM (U-Net) + LTC + TAM.
# Preserves binary/multiclass toggle and Sen12MS compatibility; adds PASTIS loader.

import os, glob, random, argparse, math
from typing import Optional, List, Dict, Tuple
import numpy as np
import rasterio
import csv
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Subset

import matplotlib.pyplot as plt, os
import matplotlib.patches as mpatches
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, r2_score, mean_absolute_error, precision_recall_curve, average_precision_score, roc_curve, roc_auc_score
from skimage.morphology import remove_small_objects, remove_small_holes

def refine_mask_opencv(pred_mask, kernel_size=3, min_size=50):
    """
    CRF-like post-processing using OpenCV morphology.
    pred_mask: np.ndarray of shape [H, W] (integer labels)

    Steps:
      1️⃣ Remove tiny noisy blobs.
      2️⃣ Fill small holes inside fields.
      3️⃣ Smooth boundaries by closing → opening.
      4️⃣ Slight Gaussian blur for visual polish.
    """
    mask = pred_mask.copy().astype(np.uint8)
    unique_vals = np.unique(mask)

    # --- Optional cleanup per class ---
    refined = np.zeros_like(mask)
    for val in unique_vals:
        if val == 0:
            continue
        binary = (mask == val).astype(np.uint8)
        binary = remove_small_objects(binary.astype(bool), min_size=min_size)
        binary = remove_small_holes(binary, area_threshold=min_size)
        binary = binary.astype(np.uint8)

        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        refined[binary > 0] = val

    # --- Final edge polish (for visualization only) ---
    refined = cv2.GaussianBlur(refined.astype(np.float32), (3, 3), 0)
    refined = np.rint(refined).astype(np.uint8)
    return refined

# --- Custom Edge-Aware Loss (replaces BoundaryLoss / EdgeLoss) ---
class EdgeAwareLoss(nn.Module):
    def __init__(self):
        super().__init__()
        gx = torch.tensor([[[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]]], dtype=torch.float32)
        gy = torch.tensor([[[-1, -2, -1],
                            [ 0,  0,  0],
                            [ 1,  2,  1]]], dtype=torch.float32)
        self.register_buffer('gx', gx.unsqueeze(0))  # [1,1,3,3]
        self.register_buffer('gy', gy.unsqueeze(0))  # [1,1,3,3]
        self.l1 = nn.L1Loss()

    def forward(self, preds, target):
        device = preds.device  # 👈 ensure same device for filters
        gx = self.gx.to(device)
        gy = self.gy.to(device)

        preds = torch.softmax(preds, dim=1)  # [B,C,H,W]

        # one-hot encode target to [B,C,H,W]
        target = F.one_hot(target.squeeze(1).long(), num_classes=preds.shape[1])
        target = target.permute(0, 3, 1, 2).float().to(device)

        # === Repeat Sobel filters per class ===
        gx = gx.repeat(preds.shape[1], 1, 1, 1)
        gy = gy.repeat(preds.shape[1], 1, 1, 1)

        pred_edges = torch.abs(F.conv2d(preds, gx, padding=1, groups=preds.shape[1])) + \
                     torch.abs(F.conv2d(preds, gy, padding=1, groups=preds.shape[1]))
        target_edges = torch.abs(F.conv2d(target, gx, padding=1, groups=target.shape[1])) + \
                       torch.abs(F.conv2d(target, gy, padding=1, groups=target.shape[1]))

        return self.l1(pred_edges, target_edges)
    
# --- Additional Boundary Focal Loss for finer edge alignment ---
class BoundaryFocalLoss(nn.Module):
    """
    Focused boundary loss encouraging model-predicted edges to align with GT edges.
    Uses Sobel gradients + focal weighting to emphasize hard boundaries.
    """
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        sobel_x = torch.tensor([[-1, 0, 1],
                                 [-2, 0, 2],
                                 [-1, 0, 1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                 [ 0,  0,  0],
                                 [ 1,  2,  1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, preds, targets):
    # preds: [B, C, H, W], targets: [B, H, W]
        with torch.no_grad():
            targets = targets.clone()
            targets[targets >= preds.shape[1]] = 0  # safety clamp

        probs = torch.softmax(preds, dim=1)

        # Focus on foreground-like probability map (mean across all non-background)
        fg_prob = 1 - probs[:, 0:1]

        edges_pred = torch.sqrt(
            F.conv2d(fg_prob, self.sobel_x, padding=1) ** 2 +
            F.conv2d(fg_prob, self.sobel_y, padding=1) ** 2
        )
        edges_true = torch.sqrt(
            F.conv2d(targets.float().unsqueeze(1), self.sobel_x, padding=1) ** 2 +
            F.conv2d(targets.float().unsqueeze(1), self.sobel_y, padding=1) ** 2
        )

        pt = 1 - torch.abs(edges_pred - edges_true)
        focal_term = self.alpha * (1 - pt.clamp(0, 1)) ** self.gamma

        loss = (focal_term * (edges_pred - edges_true).abs()).mean()
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        return loss * 10.0  # scaled down for stability

    
# Initialize globally so it’s accessible in train/eval functions
boundary_focal = BoundaryFocalLoss().to("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Repro ----------------
def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------------- Classes & Colors (Sen12MS, used for default multiclass) ----------------
IGBP_CLASSES = [
    "Evergreen Needleleaf Forests", "Evergreen Broadleaf Forests",
    "Deciduous Needleleaf Forests", "Deciduous Broadleaf Forests",
    "Mixed Forests", "Closed Shrublands", "Open Shrublands",
    "Woody Savannas", "Savannas", "Grasslands", "Permanent Wetlands",
    "Croplands", "Urban and Built-up", "Cropland/Natural Veg. Mosaics",
    "Permanent Snow and Ice", "Barren or Sparsely Vegetated", "Water Bodies"
]
CLASS_COLORS = {
    0:"#1b5e20",1:"#2e7d32",2:"#66bb6a",3:"#388e3c",4:"#81c784",5:"#c8e6c9",
    6:"#a1887f",7:"#dce775",8:"#fdd835",9:"#ffee58",10:"#64b5f6",11:"#e53935",
    12:"#9e9e9e",13:"#ef6c00",14:"#90a4ae",15:"#6d4c41",16:"#1976d2"
}

# ---------------- Utils ----------------
def robust_minmax(img: np.ndarray, p_lo=2.0, p_hi=98.0) -> np.ndarray:
    # Per-band robust scaling to [0,1]
    c,h,w = img.shape
    out = np.empty_like(img, dtype=np.float32)
    for i in range(c):
        band = img[i]
        lo,hi = np.percentile(band, [p_lo,p_hi])
        if hi <= lo: lo,hi = float(band.min()), float(band.max())
        denom = (hi-lo) if hi>0 else 1.0
        out[i] = np.clip((band-lo)/max(hi-lo,1e-6), 0.0, 1.0)
    return out

def ensure_len(x, T, mode="pad"):
    # x: np.ndarray [t, ...] or None → return exactly T time steps
    if x is None: return None
    t = x.shape[0]
    if t == T: return x
    if t > T:
        # center crop in time
        s = (t - T)//2
        return x[s:s+T]
    # pad by edge
    if mode == "pad":
        pad_pre = (T - t)//2
        pad_post = T - t - pad_pre
        pre = np.repeat(x[:1], pad_pre, axis=0)
        post = np.repeat(x[-1:], pad_post, axis=0)
        return np.concatenate([pre, x, post], axis=0)
    # repeat
    reps = math.ceil(T/t)
    y = np.concatenate([x]*reps, axis=0)[:T]
    return y

# ---------------- Dataset A: Sen12MS (spatial tiles, no temporal stack) ----------------
class Sen12MSSegCustom(Dataset):
    """
    Folder structure (example):
      root/
        ROIs1868_summer_lc/ROIs1868_summer/*.tif
        ROIs1868_summer_s1/ROIs1868_summer/*.tif
        ROIs1868_summer_s2/ROIs1868_summer/*.tif
    """
    def __init__(self, root: str, season="ROIs1868_summer",
                 use_s1=True, use_s2=True, img_size=128, task="binary",
                 include_mosaic=True):
        self.root = root
        self.season = season
        self.use_s1, self.use_s2 = use_s1, use_s2
        self.img_size = img_size
        self.task = task
        self.include_mosaic = include_mosaic

        lc_root = os.path.join(root, f"{season}_lc", season)
        s1_root = os.path.join(root, f"{season}_s1", season) if use_s1 else None
        s2_root = os.path.join(root, f"{season}_s2", season) if use_s2 else None

        lc_files = sorted(glob.glob(os.path.join(lc_root, "**/*.tif"), recursive=True))
        s1_files = sorted(glob.glob(os.path.join(s1_root, "**/*.tif"), recursive=True)) if s1_root else [None]*len(lc_files)
        s2_files = sorted(glob.glob(os.path.join(s2_root, "**/*.tif"), recursive=True)) if s2_root else [None]*len(lc_files)

        self.samples = [{"lc": lc, "s1": s1, "s2": s2} for lc, s1, s2 in zip(lc_files, s1_files, s2_files)]
        if len(self.samples)==0:
            raise RuntimeError("No samples found in Sen12MS loader. Check --root/--seasons.")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        with rasterio.open(item["lc"]) as src:
            lc = src.read(1)

        # masks
        mask = self._mask_to_target(lc)

        s1 = None
        if self.use_s1 and item["s1"]:
            with rasterio.open(item["s1"]) as src:
                s1 = robust_minmax(src.read().astype(np.float32))  # (C,H,W)

        s2 = None
        if self.use_s2 and item["s2"]:
            with rasterio.open(item["s2"]) as src:
                s2 = robust_minmax(src.read().astype(np.float32))  # (C,H,W)

        out = {"mask": torch.from_numpy(mask)}
        if self.task == "multiclass": out["mask"] = out["mask"].long()
        else: out["mask"] = out["mask"].unsqueeze(0).float()

        if s1 is not None: out["s1"] = torch.from_numpy(s1)
        if s2 is not None: out["s2"] = torch.from_numpy(s2)
        return out

    def _mask_to_target(self, mask):
        if self.task == "multiclass": return mask.astype(np.int64)
        crop_ids = [11] + ([13] if self.include_mosaic else [])
        return np.isin(mask, crop_ids).astype(np.float32)

# ---------------- Dataset B: PASTIS (temporal SITS + parcel masks) ----------------
class PASTISDataset(Dataset):
    """
    PASTIS (S2 only) and PASTIS-R (S1+S2) loader.

    Expected dirs under root:
      ANNOTATIONS/ <tile>.tif | .tiff | .npy   (recursive allowed)
      DATA_S2/     <tile>.npy or <tile>/time_*.npy
      DATA_S1A/    <tile>.npy or <tile>/time_*.npy   (optional)
      DATA_S1D/    <tile>.npy or <tile>/time_*.npy   (optional)
    """
    def __init__(self, root, T=12, use_s1=True, use_s2=True, task="multiclass", img_size=128):
        self.root = root
        self.T = T
        self.use_s1, self.use_s2 = use_s1, use_s2
        self.task = task
        self.img_size = img_size

        ann_dir = os.path.join(self.root, "ANNOTATIONS")

        def _find_masks(_ann_dir):
            # accept tif/tiff/npy and search recursively
            pats = ["*.tif", "*.tiff", "*.npy"]
            files = []
            for pat in pats:
                files += glob.glob(os.path.join(_ann_dir, pat))
                files += glob.glob(os.path.join(_ann_dir, "**", pat), recursive=True)
            return sorted(files)

        # store full mask paths
        self.mask_paths = _find_masks(ann_dir)
        if len(self.mask_paths) == 0:
            print(f"[PASTIS] Could not find masks with *.tif/*.tiff/*.npy under: {ann_dir}")
            try:
                print("[PASTIS] ANNOTATIONS listing:", os.listdir(ann_dir))
            except Exception:
                pass
            raise RuntimeError(f"No masks found in {ann_dir}")

        def _normalize_tid_from_mask(path):
            stem = os.path.splitext(os.path.basename(path))[0]
            for pref in ["ParcelIDs_", "PARCELIDs_", "PARCELIDS_", "parcelids_", "mask_", "tile_", "TILE_"]:
                if stem.startswith(pref):
                    stem = stem[len(pref):]
                    break
            return stem

        self.tile_ids = [_normalize_tid_from_mask(p) for p in self.mask_paths]

        # data roots
        self.dir_s2  = os.path.join(self.root, "DATA_S2")
        self.dir_s1a = os.path.join(self.root, "DATA_S1A")  # may not exist
        self.dir_s1d = os.path.join(self.root, "DATA_S1D")  # may not exist
        
        # ---- keep only tiles that have at least one requested modality ----
        def _has_modality(dir_root, tid, prefixes=("", "S2_", "S1A_", "S1D_")):
            if not dir_root or not os.path.isdir(dir_root):
                return False
            for pref in prefixes:
                # single .npy file
                if os.path.isfile(os.path.join(dir_root, f"{pref}{tid}.npy")):
                    return True
        # or a folder with time_*.npy
                tdir = os.path.join(dir_root, f"{pref}{tid}")
                if os.path.isdir(tdir) and glob.glob(os.path.join(tdir, "time_*.npy")):
                    return True
            return False

        kept_ids, kept_masks = [], []
        for tid, mpath in zip(self.tile_ids, self.mask_paths):
            has_s2 = self.use_s2 and _has_modality(self.dir_s2,  tid, prefixes=("", "S2_"))
            has_s1 = self.use_s1 and (_has_modality(self.dir_s1a, tid, prefixes=("", "S1A_")) or
                              _has_modality(self.dir_s1d, tid, prefixes=("", "S1D_")))
            if has_s1 or has_s2:
                kept_ids.append(tid)
                kept_masks.append(mpath)
        dropped = len(self.tile_ids) - len(kept_ids)
        if dropped > 0:
            print(f"[PASTIS] Filtered out {dropped} tiles with no requested modalities.")

        self.tile_ids = kept_ids
        self.mask_paths = kept_masks

        if len(self.tile_ids) == 0:
            raise RuntimeError("No tiles with the requested modalities were found under the provided root.")
        
        self.pid_to_cls = {}
        csv_path = os.path.join(
            self.root.replace("PASTIS-R", "PASTIS-R_PixelSet/PASTIS-R_PixelSet"),
            "metadata_parcel.csv"
        )
        if os.path.isfile(csv_path):
            try:
                with open(csv_path, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            pid = int(float(row["ID_PARCEL"]))
                            cls = int(float(row["Label"]))
                            self.pid_to_cls[pid] = cls
                        except Exception:
                            continue
                    print(f"[PASTIS] ✅ Loaded {len(self.pid_to_cls)} parcel→class mappings from {csv_path}")
                    print("Unique label values:", np.unique(list(self.pid_to_cls.values())))
            except Exception as e:
                print(f"[PASTIS] ⚠️ Failed to read mapping CSV: {e}")
        else:
            print(f"[PASTIS] ⚠️ No mapping CSV found at {csv_path}, using fallback metadata.geojson")
            
    def __len__(self):
        return len(self.tile_ids)

    def _load_time_folder_or_file(self, base_dir, tid, prefixes=("",), expected_C=None):
        if not base_dir or not os.path.isdir(base_dir):
            return None

        def to_TCHW(arr):
        # arr can be 4D or 3D. We force [T,C,H,W].
            if arr.ndim == 4:
                a0, a1 = arr.shape[0], arr.shape[1]
                if expected_C is not None:
                # Case 1: [C, T, H, W]
                    if a0 == expected_C and a1 != expected_C:
                        return np.transpose(arr, (1, 0, 2, 3))
                # Case 2: [T, C, H, W]
                    if a1 == expected_C and a0 != expected_C:
                        return arr
                # Fallback: if dim0 looks like time (usually > 12), keep; else swap
                    return arr if a0 >= a1 else np.transpose(arr, (1, 0, 2, 3))
                else:
                # No hint: heuristic — time usually > channels
                    return arr if a0 >= a1 else np.transpose(arr, (1, 0, 2, 3))
            elif arr.ndim == 3:
            # Likely [C,H,W] → add T=1
                return arr[None, ...]
            else:
                raise ValueError(f"Unexpected array shape: {arr.shape}")

        for pref in prefixes:
            file_npy = os.path.join(base_dir, f"{pref}{tid}.npy")
            if os.path.isfile(file_npy):
                arr = np.load(file_npy).astype(np.float32)
                x = to_TCHW(arr)                                        # -> [T,C,H,W]
                x = np.stack([robust_minmax(f) for f in x], axis=0)     # per-frame scale
                return x

            tdir = os.path.join(base_dir, f"{pref}{tid}")
            if os.path.isdir(tdir):
                frames = sorted(glob.glob(os.path.join(tdir, "time_*.npy")))
                if frames:
                    xs = [robust_minmax(np.load(fp).astype(np.float32)) for fp in frames]  # each [C,H,W]
                    return np.stack(xs, axis=0)  # [T,C,H,W]

        return None
    
    def __getitem__(self, idx):
        tid = self.tile_ids[idx]

        # --- helper: normalize mask to [H,W] int64 regardless of layout ---
        def _normalize_mask(arr, mask_path):
            # arr can be [H,W], [C,H,W], or [H,W,C]
            if arr.ndim == 2:
                return arr.astype(np.int64)
            if arr.ndim == 3:
                # ensure channel-first if it looks like [H,W,C]
                if arr.shape[0] not in (1, 3) and arr.shape[-1] in (1, 3):
                    arr = np.moveaxis(arr, -1, 0)  # -> [C,H,W]
                C = arr.shape[0]
                if C == 1:
                    return arr[0].astype(np.int64)  # [H,W]
                if C == 3:
                    if np.array_equal(arr[0], arr[1]) and np.array_equal(arr[1], arr[2]):
                        return arr[0].astype(np.int64)
                    # compress RGB to an integer ID (R<<16 | G<<8 | B)
                    r = arr[0].astype(np.int64); g = arr[1].astype(np.int64); b = arr[2].astype(np.int64)
                    return (r << 16) + (g << 8) + b
                raise ValueError(f"Mask has unsupported shape {arr.shape} at {mask_path}")
            raise ValueError(f"Mask has unsupported ndim {arr.ndim} at {mask_path}")

        # ---- mask ----
        mask_path = self.mask_paths[idx]
        ext = os.path.splitext(mask_path)[1].lower()
        if ext in (".tif", ".tiff"):
            with rasterio.open(mask_path) as src:
                m = src.read()  # [C,H,W] or [1,H,W]
            mask = _normalize_mask(m, mask_path)  # -> [H,W] int64
        elif ext == ".npy":
            m = np.load(mask_path)
            mask = _normalize_mask(m, mask_path)  # -> [H,W] int64
        else:
            raise ValueError(f"Unsupported mask format: {mask_path}")
        
        # map parcel IDs to class IDs if available (multiclass)
        if self.task == "multiclass" and self.pid_to_cls:
            mask = np.vectorize(lambda z: self.pid_to_cls.get(int(z), 0))(mask).astype(np.int64)
            # replace NaN (unmapped parcels) with background (0)
            mask = np.nan_to_num(mask, nan=0).astype(np.int64)
            # ensure valid range 0–18 for 19-class PASTIS setup
            mask = np.clip(mask, 0, 19)

        # final mask formatting by task
        if self.task == "binary":
            mask = (mask > 0).astype(np.float32)  # [H,W] float
            mask = mask[None, ...]                # -> [1,H,W]
        else:
            mask = mask.astype(np.int64)          # [H,W]

        # ---- load modalities ----
        s2  = self._load_time_folder_or_file(self.dir_s2,  tid, prefixes=("", "S2_"), expected_C=10)   if self.use_s2 else None
        s1a = self._load_time_folder_or_file(self.dir_s1a, tid, prefixes=("", "S1A_"),expected_C=2) if self.use_s1 else None
        s1d = self._load_time_folder_or_file(self.dir_s1d, tid, prefixes=("", "S1D_"),expected_C=2) if self.use_s1 else None


        # fuse S1A + S1D along TIME (keeps channel count constant)
        s1 = None
        if s1a is not None and s1d is not None:
            s1 = np.concatenate([s1a, s1d], axis=0)     # [Ta+Td, C, H, W]
        elif s1a is not None:
            s1 = s1a
        elif s1d is not None:
            s1 = s1d

        # pad/crop time to T
        if s1 is not None:
            s1 = ensure_len(s1, self.T)
        if s2 is not None:
            s2 = ensure_len(s2, self.T)

        # ---- to tensors ----
        sample = {"mask": torch.from_numpy(mask)}
        if self.task == "multiclass":
            sample["mask"] = sample["mask"].long()      # [H,W]
            assert sample["mask"].dim() == 2, f"Multiclass mask must be [H,W], got {tuple(sample['mask'].shape)}"
        else:
            sample["mask"] = sample["mask"].float()     # [1,H,W]
            assert sample["mask"].dim() == 3 and sample["mask"].shape[0] == 1, \
                f"Binary mask must be [1,H,W], got {tuple(sample['mask'].shape)}"

        if s1 is not None:
            sample["s1_ts"] = torch.from_numpy(s1.astype(np.float32))  # [T,C,H,W]
        if s2 is not None:
            sample["s2_ts"] = torch.from_numpy(s2.astype(np.float32))  # [T,C,H,W]
        return sample

# ---------------- Metrics ----------------
def compute_metrics(y_true, y_pred, task="binary"):
    """
    Compute evaluation metrics for binary or multiclass segmentation.
    Returns:
        miou, iou_per_class, cm, mae, r2, mean_err, acc
    """

    # --- Flatten + clean ---
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()

    # Remove NaNs/Infs
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[valid_mask], y_pred[valid_mask]

    # ---- BINARY TASK ----
    if task == "binary":
        intersection = np.logical_and(y_true == 1, y_pred == 1).sum()
        union = np.logical_or(y_true == 1, y_pred == 1).sum()
        iou = intersection / max(union, 1)
        miou = iou

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        acc = (y_true == y_pred).mean()
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mean_err = np.mean(np.abs(y_true - y_pred))

        return miou, [iou], cm, mae, r2, mean_err, acc

    # ---- MULTICLASS TASK ----
    elif task == "multiclass":
        y_true = np.array(y_true).astype(np.int64).ravel()
        y_pred = np.array(y_pred).astype(np.int64).ravel()

        # ----------------------------------------------------
        # 👇 FIXED: DO NOT modulo labels — enforce 0–18 range
        # ----------------------------------------------------
        y_true = np.clip(y_true, 0, 18)
        y_pred = np.clip(y_pred, 0, 18)

        num_classes = 19

        # optional downsample
        if y_true.size > 500_000:
            idx = np.random.choice(y_true.size, 500_000, replace=False)
            y_true, y_pred = y_true[idx], y_pred[idx]

        # confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))

        # IoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        iou_per_class = intersection / np.maximum(union, 1)

        # mean over PRESENT classes only (recommended)
        present = union > 0
        miou = np.nanmean(iou_per_class[present])

        # accuracy
        acc = (y_true == y_pred).mean()

        # regression-like metrics
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mean_err = np.mean(np.abs(y_true - y_pred))

        return miou, iou_per_class, cm, mae, r2, mean_err, acc

    else:
        raise ValueError(f"Unknown task type: {task}")



def pad_collate(batch):
    """
    Robust collate for dict samples with optional modalities.
    - Normalizes masks so they can be stacked (handles [H,W], [1,H,W], [3,H,W]).
    - Ensures s1_ts and s2_ts have consistent shapes per batch by zero-filling missing ones.
    """
    out = {}

    # ---- normalize masks to a consistent shape before stacking ----
    norm_masks = []
    for b in batch:
        m = b["mask"]
        # If mask is [3,H,W] (some dumps store RGB-like labels), take channel 0
        if m.dim() == 3 and m.shape[0] == 3:
            # if all channels equal, this keeps semantics; else fallback to first
            if torch.equal(m[0], m[1]) and torch.equal(m[1], m[2]):
                m = m[0]
            else:
                m = m[0]  # fallback: first channel
        # If binary was kept as [1,H,W], leave as is; if [H,W], also fine.
        # For multiclass we expect [H,W]; for binary we expect [1,H,W].
        norm_masks.append(m)

    # Now stack; if any are 3D [1,H,W] and others [H,W], we can make them uniform here:
    # If any entry is 3D and it's [1,H,W], promote all 2D masks to [1,H,W]
    any_3d = any(m.dim() == 3 for m in norm_masks)
    if any_3d:
        tmp = []
        for m in norm_masks:
            if m.dim() == 2:
                m = m.unsqueeze(0)  # -> [1,H,W]
            tmp.append(m)
        norm_masks = tmp

    out["mask"] = torch.stack(norm_masks, dim=0)

    # ---- helper to stack a modality with zero-fill if missing ----
    def stack_mod(key):
        tensors = [b.get(key, None) for b in batch]
        ref = next((t for t in tensors if t is not None), None)
        if ref is None:
            out[key] = None
            return
        B = len(batch)
        shape = (B,) + tuple(ref.shape)  # (B, T, C, H, W)
        dtype = ref.dtype
        stacked = torch.zeros(shape, dtype=dtype, device="cpu")  # stay on CPU for DataLoader
        for i, t in enumerate(tensors):
            if t is not None:
                stacked[i] = t
        out[key] = stacked

    stack_mod("s1_ts")
    stack_mod("s2_ts")
    return out

def init_csv_logger(outdir, task, num_classes=19):
    """Initialize a CSV file to store metrics after each epoch."""
    path = os.path.join(outdir, "metrics_log.csv")
    headers = ["epoch", "train_loss", "val_mIoU", "val_MAE", "val_R2", "val_MeanErr"]
    if task == "multiclass":
        headers += [f"IoU_class{i}" for i in range(num_classes)]
    else:
        headers += ["IoU_binary"]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
    return path

def append_csv_logger(path, epoch, train_loss, miou, iou, mae, r2, mean_err):
    """Append new epoch results to the CSV metrics file."""
    row = [epoch, train_loss, miou, mae, r2, mean_err]
    if isinstance(iou, (list, np.ndarray)):
        row.extend(iou)
    else:
        row.append(iou)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

# ---------------- Core Blocks: MSFM(3D→2D), Axial, LTC, TAM, UNet ----------------
class MSFM_3D2D(nn.Module):
    """
    Multi-Scale Feature Mapper
    1) 3D conv branches over [T,C,H,W] with kernels (temporal x spatial) ~ (3x7x7, 3x5x5, 3x3x3)
    2) Concatenate → 2D multi-scale convs (7x7,5x5,3x3) per Objective-2 description.
    """
    def __init__(self, in_ch_3d, mid3d=14, out2d=16):
        super().__init__()
        # 3D stacks
        self.c3d_7 = nn.Conv3d(in_ch_3d, mid3d, kernel_size=(3,7,7), padding=(1,3,3), stride=(1,1,1))
        self.c3d_5 = nn.Conv3d(in_ch_3d, mid3d, kernel_size=(3,5,5), padding=(1,2,2))
        self.c3d_3 = nn.Conv3d(in_ch_3d, mid3d, kernel_size=(3,3,3), padding=(1,1,1))
        self.bn3d  = nn.BatchNorm3d(mid3d*3)
        # 2D branches after time-pool
        in2d = mid3d*3
        self.c2d_7 = nn.Conv2d(in2d, out2d, 7, padding=3)
        self.c2d_5 = nn.Conv2d(in2d, out2d, 5, padding=2)
        self.c2d_3 = nn.Conv2d(in2d, out2d, 3, padding=1)
        self.bn2d  = nn.BatchNorm2d(out2d*3)

    def forward(self, x):  # x: [B, in_ch_3d, T, H, W]
        f7 = self.c3d_7(x); f5 = self.c3d_5(x); f3 = self.c3d_3(x)  # [B,mid,T,H,W]
        f = torch.cat([f7,f5,f3], dim=1)
        f = F.relu(self.bn3d(f), inplace=True)
        # temporal squeeze by mean (can try max)
        f2d = f.mean(dim=2)  # [B, mid*3, H, W]
        g7 = self.c2d_7(f2d); g5 = self.c2d_5(f2d); g3 = self.c2d_3(f2d)
        g = torch.cat([g7,g5,g3], dim=1)
        g = F.relu(self.bn2d(g), inplace=True)
        return g  # [B, out2d*3, H, W]

class AxialBlock(nn.Module):
    """
    Three axial units (row/col attention) stacked; lightweight implementation.
    """
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads=heads
        self.scale = (ch//heads) ** -0.5
        self.q_row = nn.Conv1d(ch, ch, 1); self.k_row = nn.Conv1d(ch, ch, 1); self.v_row = nn.Conv1d(ch, ch, 1)
        self.q_col = nn.Conv1d(ch, ch, 1); self.k_col = nn.Conv1d(ch, ch, 1); self.v_col = nn.Conv1d(ch, ch, 1)
        self.proj  = nn.Conv2d(ch, ch, 1)

    def _axial(self, x, along="row"):  # x: [B,C,H,W]
        B,C,H,W = x.shape
        if along=="row":
            z = x.permute(0,2,1,3).reshape(B*H, C, W)  # (BH,C,W)
            q,k,v = self.q_row(z), self.k_row(z), self.v_row(z)
            q = q.view(B*H, self.heads, C//self.heads, W)
            k = k.view(B*H, self.heads, C//self.heads, W)
            v = v.view(B*H, self.heads, C//self.heads, W)
            attn = torch.softmax((q.transpose(-1,-2) @ k) * self.scale, dim=-1)  # (BH,heads,W,W)
            y = (attn @ v.transpose(-1,-2)).transpose(-1,-2)  # (BH,heads,C//h,W)
            y = y.reshape(B,H,C,W).permute(0,2,1,3)
        else:
            z = x.permute(0,3,1,2).reshape(B*W, C, H)  # (BW,C,H)
            q,k,v = self.q_col(z), self.k_col(z), self.v_col(z)
            q = q.view(B*W, self.heads, C//self.heads, H)
            k = k.view(B*W, self.heads, C//self.heads, H)
            v = v.view(B*W, self.heads, C//self.heads, H)
            attn = torch.softmax((q.transpose(-1,-2) @ k) * self.scale, dim=-1)
            y = (attn @ v.transpose(-1,-2)).transpose(-1,-2)
            y = y.reshape(B,W,C,H).permute(0,2,3,1)
        return y  # [B,C,H,W]

    def forward(self, x):
        # Axial-1
        y1 = (self._axial(x,"row") + self._axial(x,"col"))/2
        # Axial-2
        y2 = (self._axial(y1,"row") + self._axial(y1,"col"))/2
        # Axial-3
        y3 = (self._axial(y2,"row") + self._axial(y2,"col"))/2
        return self.proj(y3)

class LTC(nn.Module):
    """
    Liquid Time Constant module: exponential smoothing across time.
    Implements St = alpha * Xt + (1-alpha) * St-1 (trainable alpha per-channel).
    """
    def __init__(self, ch, init_alpha=0.3):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,ch,1,1), float(init_alpha)))

    def forward(self, x):  # x: [B, C, T, H, W]
        B,C,T,H,W = x.shape
        alpha = torch.sigmoid(self.alpha)  # [1,C,1,1]
        s = x[:,:,0]
        outs = [s]
        for t in range(1,T):
            # Temporal dropout for regularization (5% skip)
            if self.training and torch.rand(1).item() < 0.05:
                continue
            s = alpha*x[:,:,t] + (1.0 - alpha)*s
            outs.append(s)
        y = torch.stack(outs, dim=2)  # [B,C,T,H,W]
        return y

class TAM(nn.Module):
    """
    Temporal Attention Mapper: multi-head attention along time, then remove temporal dim
    by weighted reduction (sum).
    """
    def __init__(self, ch, heads=16, pos_enc=True):
        super().__init__()
        self.heads=heads
        self.dk = ch // heads
        self.scale = self.dk ** -0.5
        self.q = nn.Conv1d(ch, ch, 1)
        self.k = nn.Conv1d(ch, ch, 1)
        self.v = nn.Conv1d(ch, ch, 1)
        self.out = nn.Conv2d(ch, 256, 3, padding=1)  # final conv to 256 channels (as doc)
        self.pos_enc = pos_enc

    def forward(self, x):  # x: [B,C,T,H,W] (C ~ 64 or 128 in STFM bottleneck)
        B,C,T,H,W = x.shape
        # flatten spatial to batch for efficiency
        x_ = x.permute(0,3,4,1,2).reshape(B*H*W, C, T)  # [BHW,C,T]
        if self.pos_enc:
            # simple sinusoidal PE over T
            pe = torch.zeros(1, C, T, device=x.device)
            pos = torch.arange(T, device=x.device).float()
            div = torch.exp(torch.arange(0,C,2, device=x.device).float() * (-math.log(10000.0)/C))
            pe[:,0::2,:] = torch.sin(pos[None,None,:]*div[...,None])
            pe[:,1::2,:] = torch.cos(pos[None,None,:]*div[...,None])
            x_ = x_ + pe

        q = self.q(x_)  # [BHW,C,T]
        k = self.k(x_)
        v = self.v(x_)
        # reshape heads
        q = q.view(q.shape[0], self.heads, self.dk, T)
        k = k.view(k.shape[0], self.heads, self.dk, T)
        v = v.view(v.shape[0], self.heads, self.dk, T)

        attn = torch.softmax((q.transpose(-1,-2) @ k) * self.scale, dim=-1)  # [BHW,h,T,T]
        y = (attn @ v.transpose(-1,-2)).transpose(-1,-2)  # [BHW,h,dk,T]
        y = y.sum(dim=-1)  # remove temporal dim by sum → [BHW,h,dk]
        y = y.reshape(B,H,W,C).permute(0,3,1,2).contiguous()  # [B,C,H,W]
        y = self.out(y)  # [B,256,H,W]
        return y

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBNAct(in_ch, out_ch)
    def forward(self, x): return self.conv(self.pool(x))

class Up(nn.Module):
    """
    Upsample then conv. We need to know the bottleneck (pre-concat) channels separately
    from the total channels after concat with the skip.
    """
    def __init__(self, in_ch, out_ch, bott_ch):
        super().__init__()
        # upsample the bottleneck tensor (no skip yet)
        self.up = nn.ConvTranspose2d(bott_ch, bott_ch, kernel_size=2, stride=2)
        # after upsample, we concat with skip -> channels = bott_ch + skip_ch = in_ch
        self.conv = ConvBNAct(in_ch, out_ch)

    def forward(self, x_up, x_skip):
        # x_up: [B, bott_ch, H, W]      (e.g., 256 at the bottleneck output)
        # x_skip: [B, skip_ch, H, W]    (e.g., 128 from encoder)
        x_up = self.up(x_up)
        if x_up.shape[-2:] != x_skip.shape[-2:]:
            x_up = F.interpolate(x_up, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x_up, x_skip], dim=1)  # -> [B, in_ch, H, W] == bott_ch + skip_ch
        return self.conv(x)


# ---------------- Senti-CNet (Objective-2) ----------------
class SentiCNet_Objective2(nn.Module):
    """
    Two temporal branches (S1, S2):
      - Each: MSFM(3D→2D) → AxialBlock
      - STFM: fuse spatially, then U-Net encoder-decoder with LTC+TAM in bottleneck
    Outputs logits (1 for binary; K for multiclass).
    """
    def __init__(self, in_ch_s1, in_ch_s2, T=12, num_classes=1, use_s1=True, use_s2=True, base=32):
        super().__init__()
        assert use_s1 or use_s2
        self.use_s1, self.use_s2 = use_s1, use_s2
        self.T = T

        # MSFM 3D input channels per branch = (in_ch * 1) (we aggregate time as 3D)
        if use_s1:
            self.ms_s1 = MSFM_3D2D(in_ch_3d=in_ch_s1, mid3d=14, out2d=16)  # → 48ch
            self.ax_s1 = AxialBlock(ch=48, heads=4)
        if use_s2:
            self.ms_s2 = MSFM_3D2D(in_ch_3d=in_ch_s2, mid3d=14, out2d=16)
            self.ax_s2 = AxialBlock(ch=48, heads=4)
        
        if use_s1 and use_s2:
            self.adapter = CrossModalAdapter(48)   # after MSFM+Axial outputs

        # STFM: fuse features from S1 & S2
        if use_s1 and use_s2:
            pre_in = 48 if hasattr(self, "adapter") else 96
        else:
            pre_in = 48

        # pre-fusion refine to 64
        self.pre = ConvBNAct(pre_in, 64)

        # Encoder (3 levels as doc): 64→128→256
        self.down1 = Down(64, 64)     # H,W → H/2,W/2
        self.down2 = Down(64, 128)    # → H/4,W/4
        self.down3 = Down(128, 128)   # → H/8,W/8 (keep 128 to align with doc before TAM)

        # Bottleneck temporal processing: LTC + TAM
        self.ltc = LTC(ch=128, init_alpha=0.3)
        self.tam = TAM(ch=128, heads=16, pos_enc=True)  # → 256 channels

        # Decoder with transpose convs + skips
        self.up3 = Up(in_ch=(256 + 128), out_ch=128, bott_ch=256)    # up from H/8 to H/4
        self.up2 = Up(in_ch=(128 + 128),  out_ch=64,  bott_ch=128)     # H/4 to H/2
        self.up1 = ConvBNAct(64, 64)
        
        self.att_refine = nn.Conv2d(64, 1, 1)

        # Final head
        self.head = nn.Conv2d(64, num_classes, 1)

    def forward(self, s1_ts=None, s2_ts=None):
        # Inputs for each branch are [B,T,C,H,W]; we transpose to [B,C,T,H,W] for 3D convs
        feats = []

        if self.use_s1 and s1_ts is not None:
            B,T,C,H,W = s1_ts.shape
            x = s1_ts.permute(0,2,1,3,4).contiguous()   # [B,C,T,H,W]
            f = self.ms_s1(x)                           # [B,48,H,W]
            f = self.ax_s1(f)                           # [B,48,H,W]
            feats.append(f)

        if self.use_s2 and s2_ts is not None:
            B,T,C,H,W = s2_ts.shape
            x = s2_ts.permute(0,2,1,3,4).contiguous()
            f = self.ms_s2(x)
            f = self.ax_s2(f)
            feats.append(f)

        assert len(feats)>0, "At least one modality must be provided"
        if len(feats) == 1:
            z = feats[0]
        else:
            # Ensure both modalities have matching spatial dimensions
            if feats[0].shape[-2:] != feats[1].shape[-2:]:
                feats[1] = F.interpolate(feats[1], size=feats[0].shape[-2:], mode='bilinear', align_corners=False)
            # Efficient radar–optical fusion via CrossModalAdapter
            z = self.adapter(feats[0], feats[1])                 # fused

        z0 = self.pre(z)                                # [B,64,H,W]
        e1 = self.down1(z0)                             # [B,64,H/2,W/2]
        e2 = self.down2(e1)                             # [B,128,H/4,W/4]
        e3 = self.down3(e2)                             # [B,128,H/8,W/8]

        # Bottleneck temporal modules expect [B,C,T,H,W]. Recreate a pseudo-time stack by repeating features across T,
        # or pass real temporal features via a separate hook. Here we repeat e3 over T to apply LTC/TAM consistently.
        B,C,H8,W8 = e3.shape
        e3_ts = e3.unsqueeze(2).repeat(1,1,self.T,1,1)  # [B,128,T,H/8,W/8]
        e3_ltc = self.ltc(e3_ts)                        # [B,128,T,H/8,W/8]
        bott = self.tam(e3_ltc)                         # [B,256,H/8,W/8]

        d3 = self.up3(bott, e3)                         # → [B,128,H/4,W/4]
        d2 = self.up2(d3, e2)                           # → [B,64, H/2,W/2]
        d1 = self.up1(d2)                               # → [B,64, H/2,W/2]
        att = torch.sigmoid(self.att_refine(d1))
        edge_enhance = d1 * att

        # Lightweight Laplacian sharpening (improves crispness of predicted parcel boundaries)
        edge_kernel = torch.tensor([[0, -1, 0],
                                    [-1, 4, -1],
                                    [0, -1, 0]], dtype=edge_enhance.dtype, device=edge_enhance.device).view(1,1,3,3)
        sharp = F.conv2d(edge_enhance.mean(1, keepdim=True), edge_kernel, padding=1)
        edge_enhance = edge_enhance + 0.1 * sharp

        out = self.head(F.interpolate(edge_enhance, scale_factor=2, mode="bilinear", align_corners=False))

        return out

# ---------------- Visualization ----------------
def plot_legend(save=None):
    fig,ax = plt.subplots(figsize=(10,4))
    patches = [plt.matplotlib.patches.Patch(color=CLASS_COLORS[i], label=IGBP_CLASSES[i]) for i in range(17)]
    ax.legend(handles=patches, loc="center", ncol=3, fontsize=8); ax.axis("off")
    plt.title("IGBP Classes"); 
    if save: plt.savefig(save, dpi=200)
    plt.close(fig)

def plot_triplet(*args, task="multiclass", save=None, save_path=None):

    import numpy as np
    import matplotlib.pyplot as plt

    # extract inputs
    if len(args) == 3:
        rgb, gt, pr = args
    else:
        _, rgb, gt, pr = args

    if save_path is None:
        save_path = save if save else "triplet.png"

    # tensors → numpy
    to_np = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else x
    rgb = to_np(rgb)
    gt  = to_np(gt)
    pr  = to_np(pr)

    # CHW → HWC
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = np.transpose(rgb, (1, 2, 0))

    # >>> TSViT OFFICIAL COLOR PALETTE <<<
    COLORS_19 = np.array([
        [0,0,0],[140,40,40],[40,140,40],[40,40,140],[170,150,35],
        [180,60,120],[75,180,75],[30,80,30],[80,30,30],[80,80,180],
        [10,130,150],[150,80,10],[200,80,80],[170,120,120],[200,200,80],
        [120,200,80],[80,200,120],[80,120,200],[160,180,210]
    ], dtype=np.uint8)

    gt_rgb = COLORS_19[np.clip(gt,0,18)]
    pr_rgb = COLORS_19[np.clip(pr,0,18)]

    # plotting
    fig, axs = plt.subplots(1,3, figsize=(9,3))
    plt.subplots_adjust(wspace=0, hspace=0)

    for ax in axs:
        ax.axis('off')

    axs[0].imshow(rgb)
    axs[1].imshow(gt_rgb)
    axs[2].imshow(pr_rgb)

    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

def _to_hwc_rgb(arr):
    if arr is None: return None
    if not isinstance(arr, np.ndarray):
        arr = arr.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] in (1,3):  # CHW->HWC
        arr = np.transpose(arr, (1,2,0))
    return arr

def _to_hw(arr):
    if arr is None: return None
    if not isinstance(arr, np.ndarray):
        arr = arr.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr

def plot_color_layers(rgb, gt=None, prob_map=None, bin_mask=None, save=None):
    """
    rgb:      [H,W,3] or [3,H,W]
    gt:       [H,W] (0/1)
    prob_map: [H,W] float in [0,1]   (from evaluate -> prob_vis)
    bin_mask: [H,W] 0/1 prediction   (from evaluate -> pr)
    """
    rgb = _to_hwc_rgb(rgb)
    gt  = _to_hw(gt)
    P   = _to_hw(prob_map)
    M   = _to_hw(bin_mask)

    H, W = (rgb.shape[0], rgb.shape[1]) if rgb is not None else (gt.shape[0], gt.shape[1])

    # --- Panel 1: RGB ---
    ncols = 4 if (P is not None) else 3
    fig, axs = plt.subplots(1, ncols, figsize=(4*ncols, 4))

    axs[0].imshow(rgb if rgb is not None else np.zeros((H,W,3), dtype=np.uint8))
    axs[0].set_title("S2 RGB"); axs[0].axis("off")

    # --- Panel 2: GT (if available) ---
    if gt is not None:
        axs[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axs[1].set_title("Ground Truth"); axs[1].axis("off")
    else:
        axs[1].imshow(np.zeros((H,W)), cmap="gray", vmin=0, vmax=1)
        axs[1].set_title("Ground Truth (n/a)"); axs[1].axis("off")

    # --- Panel 3: Connected-components coloring of prediction (panoptic-ish) ---
    if M is not None:
        try:
            from scipy import ndimage as ndi
            labeled, ncomp = ndi.label(M.astype(np.uint8))
        except Exception:
            labeled, ncomp = M.astype(np.uint8), 2  # fallback

        axs[2].imshow(labeled, cmap="tab20")
        axs[2].set_title(f"Prediction components ({int(M.sum())} px crop, {int(ncomp)} objs)")
        axs[2].axis("off")
    else:
        axs[2].imshow(np.zeros((H,W)), cmap="gray")
        axs[2].set_title("Prediction (n/a)"); axs[2].axis("off")

    # --- Panel 4 (optional): probability heatmap with overlay on RGB ---
    if P is not None:
        # overlay prob on RGB for “topographic layer” look
        if rgb is None:
            base = np.zeros((H,W,3), dtype=np.float32)
        else:
            base = rgb.astype(np.float32)
            base = (base - base.min()) / max(1e-6, (base.max() - base.min()))
        overlay = P  # [H,W] in [0,1]

        axs[3].imshow(base)
        im = axs[3].imshow(overlay, cmap="magma", vmin=0.0, vmax=1.0, alpha=0.6)
        axs[3].set_title("Crop probability (overlay)"); axs[3].axis("off")
        cbar = fig.colorbar(im, ax=axs[3], fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("P(crop)", rotation=270, labelpad=10)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200)
        plt.close(fig)
    else:
        plt.show()

# ---------------- Train/Eval ----------------
def train_one_epoch(model, train_loader, opt, device, scaler, task, ce, dice, ftl, edge_loss, epoch, num_classes):
    model.train()
    running_loss = 0.0
    used_batches = 0
    loop = tqdm(train_loader, desc=f"Training Epoch {epoch}", leave=False)

    for b_idx, batch in enumerate(loop):
        y = batch["mask"].to(device, non_blocking=True)
        if task == "multiclass":
            y = torch.clamp(y, 0, num_classes - 1)  # ensures 0 ≤ label < 19
        x_s1_ts = batch.get("s1_ts")
        x_s2_ts = batch.get("s2_ts")
        x_s1    = batch.get("s1")
        x_s2    = batch.get("s2")

        # --- inputs on device (+ temporal masking if present) ---
        if (x_s1_ts is not None) or (x_s2_ts is not None):
            s1_in = temporal_masking(x_s1_ts.to(device, non_blocking=True), mask_prob = 0.10) if x_s1_ts is not None else None
            s2_in = temporal_masking(x_s2_ts.to(device, non_blocking=True), mask_prob = 0.10) if x_s2_ts is not None else None
        else:
            s1_in = x_s1.to(device, non_blocking=True).unsqueeze(1) if x_s1 is not None else None  # [B,1,C,H,W]
            s2_in = x_s2.to(device, non_blocking=True).unsqueeze(1) if x_s2 is not None else None

        # --- empty batch guard ---
        if (s1_in is None) and (s2_in is None):
            loop.set_postfix_str("skip(empty)")
            continue

        opt.zero_grad(set_to_none=True)

        # forward under AMP, but do the loss in fp32
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            preds = model(s1_ts=s1_in, s2_ts=s2_in)
            if preds.shape[-2:] != y.shape[-2:]:
                preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)

            # ---- Multiclass Loss ----
            # preds: [B, 19, H, W], y: [B, H, W] (long)
            #loss = ce(preds, y.long())
            # ---- Multiclass Loss (Edge + Dice Fusion) ----
            with torch.amp.autocast("cuda", enabled=False):
                p32 = preds.float()

                if task == "multiclass":
                    # primary CE loss
                    y_expanded = y.unsqueeze(1)  # [B, 1, H, W]
                    # --- Cross-Entropy + focal re-weighting for small parcels ---
                    loss_ce = ce(p32, y.long())
                    # focal factor: emphasize under-represented / uncertain pixels
                    with torch.no_grad():
                        probs = torch.softmax(p32, dim=1)
                        focal_factor = (1 - probs.gather(1, y.unsqueeze(1)).clamp_min(1e-6)) ** 2
                    loss_ce = (loss_ce * focal_factor.squeeze(1)).mean()

                    # other complementary losses
                    loss_dice = dice(p32, y.unsqueeze(1)) if dice else 0.0
                    loss_edge = edge_loss(p32, y_expanded) if edge_loss else 0.0

                    # stronger edge weighting for sharper parcel borders
                    loss_bf = boundary_focal(p32, y)

                    loss = (
                        0.65 * loss_ce +    # CE + focal
                        0.20 * loss_dice +
                        0.15 * loss_edge +  # ↑ edge weight
                        0.05 * loss_bf
                    )
                    if b_idx % 50 == 0:
                        print(f"CE={loss_ce.item():.3f}, DICE={loss_dice.item():.3f}, EDGE={loss_edge.item():.3f}, BF={loss_bf.item():.3f}")


                elif task == "binary":
                    y32 = y.float()
                    loss_ce = ce(p32, y32)
                    loss_dice = dice(p32, y32)
                    loss = 0.7 * loss_ce + 0.3 * loss_dice


        # match GT spatial size
        if preds.shape[-2:] != y.shape[-2:]:
            preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)

        # sanitize logits
        if not torch.isfinite(preds).all():
            preds = torch.nan_to_num(preds, nan=0.0, posinf=20.0, neginf=-20.0)
        preds = preds.clamp(-20, 20)

        # guard bad loss (skip batch)
        if not torch.isfinite(loss):
            print("⚠️ NaN/Inf loss — batch skipped")
            opt.zero_grad(set_to_none=True)
            continue

        # backward + step with clipping
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.75)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.75)
            opt.step()

        running_loss += float(loss.item())
        used_batches += 1
        loop.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(1, used_batches)

@torch.no_grad()
def evaluate(model, val_loader, device, task, epoch=None):
    model.eval()
    all_preds, all_targets = [], []
    prob_vis = None
    rgb, gt, pr = None, None, None

    loop = tqdm(val_loader, desc="Validating", leave=False, smoothing=0.1)
    for b_idx, batch in enumerate(loop):
        y = batch["mask"].to(device, non_blocking=True)
        x_s1_ts = batch.get("s1_ts"); x_s2_ts = batch.get("s2_ts")
        x_s1    = batch.get("s1");    x_s2    = batch.get("s2")

        # --- EMPTY BATCH GUARD ---
        if (x_s1_ts is None and x_s2_ts is None) and (x_s1 is None and x_s2 is None):
            loop.set_postfix_str("skip(empty)")
            continue

        # --- FORWARD ---
        if (x_s1_ts is not None) or (x_s2_ts is not None):
            if x_s1_ts is not None: x_s1_ts = x_s1_ts.to(device, non_blocking=True)
            if x_s2_ts is not None: x_s2_ts = x_s2_ts.to(device, non_blocking=True)
            preds = model(s1_ts=x_s1_ts, s2_ts=x_s2_ts)
        else:
            if x_s1 is not None: x_s1 = x_s1.to(device, non_blocking=True).unsqueeze(1)
            if x_s2 is not None: x_s2 = x_s2.to(device, non_blocking=True).unsqueeze(1)
            preds = model(s1_ts=x_s1, s2_ts=x_s2)

        # --- spatial match ---
        if preds.shape[-2:] != y.shape[-2:]:
            preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)
            
        if task == "multiclass":
            with torch.amp.autocast("cuda", enabled=False):
                p32 = preds.float()

        # Use same CE + Dice + Edge fusion
            # === SAME CLASS WEIGHTS FOR VALIDATION ===
            class_weights = torch.tensor([
            1.0, 1.4, 1.6, 1.8, 1.5, 1.3, 1.7, 1.8, 1.9,
            1.9, 1.6, 1.5, 1.2, 1.7, 1.4, 1.4, 1.0, 1.3, 1.5
            ], device=device)
            ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
            dice = DiceCELoss(to_onehot_y=True, softmax=True)
            edge_loss = EdgeAwareLoss()

            loss_ce = ce(p32, y.long())
            loss_dice = dice(p32, y.unsqueeze(1))
            loss_edge = edge_loss(p32, y.long())
            loss_bf = boundary_focal(p32, y)
            val_loss = 0.65 * loss_ce + 0.20 * loss_dice + 0.15 * loss_edge + 0.05 * loss_bf

        # Optional: show averaged validation loss for first few batches
        if b_idx == 0:
            loop.set_postfix(val_loss=f"{val_loss.item():.4f}")

        # --- Binary Task ---
        if task == "binary":
            prob_b = torch.sigmoid(preds)
            all_targets.append(y.detach().cpu().numpy().reshape(-1))
            all_preds.append(prob_b.detach().cpu().numpy().reshape(-1))

            if b_idx == 0 and prob_vis is None:
                pr_prob_preview = prob_b[0, 0].detach().cpu().numpy()
                gt_preview = (y[0,0] if y.dim()==4 else y[0]).detach().cpu().numpy()
                prob_vis = pr_prob_preview.copy()

        # --- Multiclass Task ---
        elif task == "multiclass":
            preds_cls = preds.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds_cls.reshape(-1))
            all_targets.extend(y.cpu().numpy().reshape(-1))
            # 🔍 Debug: show predicted class distribution (first batch only)
            if b_idx == 0:
                pr_np = preds_cls[0]  # first image in batch
                unique_classes, counts = np.unique(pr_np, return_counts=True)
                print("🔍 Pred class histogram:", dict(zip(unique_classes.tolist(), counts.tolist())))

            if b_idx == 0:
                pr = preds_cls[0]
                gt = y[0].detach().cpu().numpy()

        # --- RGB Extraction (safe) ---
        if b_idx == 0 and batch.get("s2_ts") is not None:
            try:
                s2 = batch["s2_ts"][0].detach().cpu().numpy()  # [T,C,H,W]
                rgb = np.median(s2[:, :3], axis=0)             # median composite across T
                if rgb.shape[0] in (1, 3):                     # CHW → HWC
                    rgb = np.transpose(rgb, (1, 2, 0))
                if rgb.ndim != 3 or rgb.shape[2] != 3:
                    raise ValueError(f"Unexpected RGB shape {rgb.shape}")
            except Exception as e:
                print(f"⚠️ RGB extract failed: {e}")
                rgb = None

    # ====== After loop ======
    if len(all_targets) == 0:
        return 0.0, [], None, 0.0, 0.0, 0.0, 0.0, None, None, None, None, float("nan"), float("nan")

    # --- Binary ---
    if task == "binary":
        y_all = np.concatenate(all_targets)
        p_all = np.concatenate(all_preds)
        yb = y_all > 0.5
        miou, iou, cm, mae, r2, mean_err, acc = compute_metrics(y_all, (p_all > 0.5).astype(np.uint8), task)
        return miou, iou, cm, mae, r2, mean_err, acc, rgb, gt_preview, (pr_prob_preview > 0.5).astype(np.uint8), prob_vis, float("nan")

    # --- Multiclass ---
    elif task == "multiclass":
        all_preds = np.array(all_preds).reshape(-1)
        all_targets = np.array(all_targets).reshape(-1)
        miou, iou, cm, mae, r2, mean_err, acc = compute_metrics(all_targets, all_preds, task)

        # Visualization
        try:
            if rgb is not None and pr is not None and gt is not None:
                import os
                from datetime import datetime

                # Absolute output base directory
                outdir = r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2"

                # Create epoch-specific folder
                epoch_dir = os.path.join(outdir, f"epoch_{epoch:04d}" if epoch is not None else "val_visuals")
                os.makedirs(epoch_dir, exist_ok=True)

                # Timestamp for unique names
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                # --- 1️⃣ Save RAW prediction (plot_triplet) ---
                raw_path = os.path.join(epoch_dir, f"triplet_raw_epoch{epoch:04d}_{b_idx:03d}_{timestamp}.png")

                # ✅ Extract one Sentinel-1 frame for visualization (mean VV/VH if 2-channel)
                s1_img = None
                if batch.get("s1_ts") is not None:
                    s1 = batch["s1_ts"][0].detach().cpu().numpy()  # [T,C,H,W]
                    s1_img = np.mean(s1, axis=(0, 1))  # mean over time and channels
                elif batch.get("s1") is not None:
                    s1 = batch["s1"][0].detach().cpu().numpy()
                    s1_img = np.mean(s1, axis=0) if s1.ndim == 3 else s1

                plot_triplet(s1_img, rgb, gt, pr, task=task, prob_map=prob_vis, save=raw_path)
                print(f"🖼️ Saved pre-refinement visualization → {raw_path}")

        # --- 2️⃣ Apply OpenCV refinement ---
                try:
                    pr_refined = refine_mask_opencv(pr)
                    print("✅ Applied OpenCV CRF-like refinement for sharper boundaries.")

                    refined_path = os.path.join(epoch_dir, f"triplet_refined_epoch{epoch:04d}_{b_idx:03d}_{timestamp}.png")
                    plot_triplet(s1_img, rgb, gt, pr_refined, task=task, prob_map=prob_vis, save=refined_path)
                    print(f"🖼️ Saved post-refinement visualization → {refined_path}")

                    # --- 3️⃣ Save side-by-side comparison ---
                    raw_img = cv2.imread(raw_path)
                    ref_img = cv2.imread(refined_path)

                    if raw_img is not None and ref_img is not None:
                        ref_img = cv2.resize(ref_img, (raw_img.shape[1], raw_img.shape[0]))
                        side_by_side = np.hstack([raw_img, ref_img])
                        compare_path = os.path.join(epoch_dir, f"comparison_epoch{epoch:04d}_{b_idx:03d}_{timestamp}.png")
                        cv2.imwrite(compare_path, side_by_side)
                        print(f"🖼️ Saved side-by-side comparison → {compare_path}")
                    else:
                        print("⚠️ OpenCV read failed for raw/refined image.")

                except Exception as e:
                    print(f"⚠️ Refinement failed: {e}")

        except Exception as outer_e:
            print(f"⚠️ Visualization block failed: {outer_e}")
                # === 🔽 Save flattened labels for analysis plots ===
        try:
            save_dir = r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2"
            os.makedirs(save_dir, exist_ok=True)
            np.save(os.path.join(save_dir, "gt_labels.npy"), np.array(all_targets, dtype=np.int16))
            np.save(os.path.join(save_dir, "pred_labels.npy"), np.array(all_preds, dtype=np.int16))
            print(f"✅ Saved flattened label arrays for histogram/confusion matrix in {save_dir}")
        except Exception as e:
            print(f"⚠️ Could not save label arrays: {e}")

        return miou, iou, cm, mae, r2, mean_err, acc, rgb, gt, pr, prob_vis

    # ---- PR / ROC on probabilities (no thresholding) ----
    y_true_bin = (y_all > 0.5).astype(np.uint8)

    precision, recall, _ = precision_recall_curve(y_true_bin, p_all)
    auprc = average_precision_score(y_true_bin, p_all)

    fpr, tpr, _ = roc_curve(y_true_bin, p_all)
    auc_roc = roc_auc_score(y_true_bin, p_all)

    print(f"[eval] AUPRC={auprc:.3f} | ROC-AUC={auc_roc:.3f}", flush=True)

    # (optional quick plots; comment out if you don’t want files)
    try:
        plt.figure(figsize=(4.5,4))
        plt.plot(recall, precision)
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"PR (AP={auprc:.3f})"); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "pr_curve.png"), dpi=160); plt.close()

        plt.figure(figsize=(4.5,4))
        plt.plot(fpr, tpr)
        plt.xlabel("FPR"); plt.ylabel("TPR")
        plt.title(f"ROC (AUC={auc_roc:.3f})"); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "roc_curve.png"), dpi=160); plt.close()
    except Exception:
        pass

        
        pr = (pr_prob_preview > best_thr).astype(np.uint8) if 'pr_prob_preview' in locals() else None
        gt = gt_preview if 'gt_preview' in locals() else None

        # binarize for metrics
        all_preds = (p_all > best_thr).astype(np.uint8)
        all_targets = y_all.astype(np.uint8)

        # preview mask using same threshold
        if 'pr_prob_preview' in locals():
            pr = (pr_prob_preview > best_thr).astype(np.uint8)
            gt = gt_preview
    else:
        # already lists extended with ints; convert to flat arrays
        all_preds = np.array(all_preds).reshape(-1)
        all_targets = np.array(all_targets).reshape(-1)

    miou, iou, cm, mae, r2, mean_err, acc = compute_metrics(all_targets, all_preds, task)

    if task == "binary":
        return miou, iou, cm, mae, r2, mean_err, acc, rgb, gt, pr, prob_vis, auprc, auc_roc
    else:
    # no PR/ROC for multiclass; return NaNs for placeholders
        return miou, iou, cm, mae, r2, mean_err, acc, rgb, gt, pr, prob_vis, float("nan")
    


# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser()
    # ---------------- Dataset options ----------------
    p.add_argument("--init_from", type=str, default=None,
               help="Path to a checkpoint (.pth) to load weights from before training")
    p.add_argument("--save_every", type=int, default=10,
               help="Save previews/checkpoints every N epochs")
    p.add_argument("--dataset", type=str, default="pastis", choices=["sen12ms", "pastis"],
                   help="Dataset type: 'sen12ms' (static) or 'pastis' (temporal)")
    p.add_argument("--root", type=str, required=True, help="Path to dataset root folder")
    p.add_argument("--seasons", nargs="*", default=None,
                   help="For Sen12MS only: specify season(s) e.g. ROIs2017_summer")
    p.add_argument("--T", type=int, default=12,
                   help="Temporal length (PASTIS time steps used; padded/cropped)")

    # ---------------- Modalities ----------------
    p.add_argument("--use_s1", action="store_true", help="Use Sentinel-1 (SAR) branch")
    p.add_argument("--use_s2", action="store_true", help="Use Sentinel-2 (optical) branch")

    # ---------------- Task options ----------------
    p.add_argument("--task", type=str, default="binary", choices=["binary", "multiclass"])
    p.add_argument("--include_mosaic", action="store_true",
                   help="(Sen12MS binary) treat class 13 as crop")

    # ---------------- Training hyperparameters ----------------
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default="./outputs_obj2")
    
    # ---------------- Output Directory (NEW) ----------------
    args = p.parse_args()
    
    # ---------------- Force output directory ----------------
    args.outdir = r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2"
    os.makedirs(args.outdir, exist_ok=True)

    # ---------------- Environment setup ----------------
    if not args.use_s1 and not args.use_s2:
        args.use_s1 = True
        args.use_s2 = True

    os.makedirs(args.outdir, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------------- Dataset loading ----------------
    if args.dataset == "sen12ms":
        assert args.seasons is not None and len(args.seasons) > 0, \
            "Please specify at least one season for Sen12MS (e.g. --seasons ROIs2017_summer)"
        full = Sen12MSSegCustom(root=args.root,
                                season=args.seasons[0],
                                use_s1=args.use_s1,
                                use_s2=args.use_s2,
                                img_size=args.img_size,
                                task=args.task,
                                include_mosaic=args.include_mosaic)
    else:  # PASTIS
        full = PASTISDataset(root=args.root,
                             T=args.T,
                             use_s1=args.use_s1,
                             use_s2=args.use_s2,
                             task=args.task,
                             img_size=args.img_size)

    # ---------------- Split train/val ----------------
    idxs = list(range(len(full)))
    random.shuffle(idxs)
    v = int(len(full) * args.val_ratio)
    train_ds = Subset(full, idxs[v:])
    val_ds = Subset(full, idxs[:v])

    train_loader = DataLoader(train_ds,
                              batch_size=args.batch_size,
                              shuffle=True,
                              num_workers=args.num_workers,
                              pin_memory=True,
                              persistent_workers = True,
                              prefetch_factor=4,
                              collate_fn=pad_collate,
                              )
    val_loader = DataLoader(val_ds,
                            batch_size=args.batch_size,
                            shuffle=True,
                            num_workers=args.num_workers,
                            pin_memory=True,
                            persistent_workers = True,
                            prefetch_factor= 4,
                            collate_fn=pad_collate,
                            )

    # ---------------- Determine channels dynamically ----------------
    samp = full[0]
    print("sample shapes:",
      "s1_ts" if "s1_ts" in samp else None, (tuple(samp["s1_ts"].shape) if "s1_ts" in samp else None),
      "s2_ts" if "s2_ts" in samp else None, (tuple(samp["s2_ts"].shape) if "s2_ts" in samp else None),
      flush=True)
    if "s1_ts" in samp or "s2_ts" in samp:
        in_ch_s1 = samp["s1_ts"].shape[1] if args.use_s1 and "s1_ts" in samp else 0
        in_ch_s2 = samp["s2_ts"].shape[1] if args.use_s2 and "s2_ts" in samp else 0
    else:
        in_ch_s1 = samp["s1"].shape[0] if args.use_s1 and "s1" in samp else 0
        in_ch_s2 = samp["s2"].shape[0] if args.use_s2 and "s2" in samp else 0

    num_classes = 1 if args.task == "binary" else 19
    
    print("in_ch_s1:", in_ch_s1, "in_ch_s2:", in_ch_s2, "num_classes:", num_classes, flush=True)

    # ---------------- Model setup ----------------
    model = SentiCNet_Objective2(in_ch_s1,
                                 in_ch_s2,
                                 T=args.T,
                                 num_classes=num_classes,
                                 use_s1=args.use_s1,
                                 use_s2=args.use_s2,
                                 base=32).to(device)

    # === Resume from last checkpoint if available ===
    resume_path = r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2\Stable_Path.pth"
    if os.path.exists(resume_path):
        try:
            checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
            print("🔁 Loaded weights-only checkpoint safely.")
        except TypeError:
            checkpoint = torch.load(resume_path, map_location=device)
            print("🔁 Loaded full checkpoint (legacy format).")


    # ✅ Handle both full checkpoints and plain state_dict files
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            if "optimizer_state_dict" in checkpoint:
                opt.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint.get("epoch", 0) + 1
            print(f"🔁 Resumed full checkpoint from epoch {start_epoch}")
        else:
            model.load_state_dict(checkpoint, strict=False)
            start_epoch = 1
            print("🔁 Resumed weights-only checkpoint (no optimizer state).")
    else:
        start_epoch = 1
        print("🚀 Training from scratch — no checkpoints found.")
    # ---------------- Optimizer & scheduler ----------------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    opt, T_0 = 100, T_mult = 1, eta_min=3e-6
    )

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    # ---------------- Losses ----------------
    if args.task == "binary":
        ce = nn.CrossEntropyLoss(pos_weight=torch.tensor([4.0], device=device))  # class-balanced
        dice = DiceLoss()
        ftl = FocalTverskyLoss()
        edge_loss = EdgeAwareLoss()
    else:
        # === CLASS-WEIGHTED CROSS-ENTROPY ===
        class_weights = torch.tensor([
            1.0, 1.4, 1.6, 1.8, 1.5, 1.3, 1.7, 1.8, 1.9,
            1.9, 1.6, 1.5, 1.2, 1.7, 1.4, 1.4, 1.0, 1.3, 1.5
        ], device=device)
        ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        dice = DiceCELoss(to_onehot_y=True, softmax=True)
        ftl = None
        edge_loss = EdgeAwareLoss()

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # ---------------- CSV Logger ----------------
    csv_path = init_csv_logger(args.outdir, args.task, num_classes)
    # --- Exponential Moving Average (EMA) for smoother validation ---
    ema_decay = 0.9997
    ema_state = {k: v.clone().detach() for k, v in model.state_dict().items()}

    def update_ema(model_state):
        for k, v in model_state.items():
            if k not in ema_state:
                ema_state[k] = v.clone().detach()
                continue

        # Skip non-floating tensors (like num_batches_tracked)
            if not torch.is_floating_point(v):
                ema_state[k] = v.clone().detach()
                continue

        # Match dtype/device before blending
            if ema_state[k].dtype != v.dtype or ema_state[k].device != v.device:
                ema_state[k] = v.clone().detach()
                continue

            ema_state[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay)

    # ---------------- Training Loop ----------------
    best_mIoU = 0.0
    best_path = os.path.join(args.outdir, "best_model.pth")
    plot_legend(os.path.join(args.outdir, "legend.png"))

    for epoch in range(start_epoch, args.epochs + 1): 
        tr_loss = train_one_epoch(model, train_loader, opt, device, scaler,
                                  args.task, ce, dice, ftl, edge_loss, epoch, num_classes)
        # Update EMA after each epoch
        update_ema(model.state_dict())

        try:
            # Evaluate using EMA weights for smoother metrics
            backup = model.state_dict()
            model.load_state_dict(ema_state, strict=False)
            miou, iou, cm, mae, r2, mean_err, acc, rgb, gt, pr, prob_vis = evaluate(model, val_loader, device, args.task, epoch)
        except Exception as e:
            print(f"⚠️ Evaluation error: {e}")
            miou, iou, cm, mae, r2, mean_err, acc, rgb, gt, pr, prob_vis= 0, None, None, 0, 0, 0, 0, None, None, None, None


        sched.step(miou)
        # --- Optional low-LR fine phase ---
        if epoch > 450 and opt.param_groups[0]["lr"] > 1e-5:
            opt.param_groups[0]["lr"] = 1e-5

        print(f"Epoch {epoch:02d} | TrainLoss {tr_loss:.4f} | "
            f"Val mIoU {miou:.3f} | Acc {acc:.3f} | MAE {mae:.3f} | R² {r2:.3f} | MeanErr {mean_err:.3f}")

        # 🔽 Log to CSV
        append_csv_logger(csv_path, epoch, tr_loss, miou, iou, mae, r2, mean_err)

        # Save best + rolling checkpoints
        if miou > best_mIoU:
            best_mIoU = miou
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ Saved best to {best_path}")

        if True:
            block_dir = os.path.join(
            r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2",
            f"epoch_{epoch:04d}"
            )
            os.makedirs(block_dir, exist_ok=True)

            best_path = os.path.join(r"C:\Users\PC_01\Desktop\Cropnet v2\outputs_obj2", "best_model.pth")
            # prepare visualization for this epoch
            if rgb is not None and gt is not None and pr is not None:
                try:
                    if args.task == "multiclass":
                    # Pass integer label maps directly; plot_triplet handles colorization internally
                        plot_triplet(
                            rgb, gt, pr, task="multiclass",
                            save=os.path.join(block_dir, f"triplet_epoch{epoch:04d}.png")
                         )
                    else:
                    # Regular binary visualization
                        plot_triplet(
                        rgb, gt, pr, task=args.task,
                        save=os.path.join(block_dir, f"triplet_epoch{epoch:04d}.png")
                        )

            # regular binary visualization
                        plot_triplet(
                        rgb, gt, pr, task=args.task,
                        save=os.path.join(block_dir, f"triplet_epoch{epoch:04d}.png")
                        )

        # optional overlay map
                    if prob_vis is not None:
                        plot_color_layers(
                        rgb=rgb, gt=gt, prob_map=prob_vis,
                        save=os.path.join(block_dir, f"layers_epoch{epoch:04d}.png")
                        )

                except Exception as e:
                    print(f"⚠️ plot_triplet skipped: {e}")

            # checkpoint for this block
            ckpt_file = os.path.join(block_dir, f"model_epoch{epoch:04d}.pth")
            torch.save(model.state_dict(), ckpt_file)

    # preview for this block
            if rgb is not None and gt is not None and pr is not None:
                try:
                    plot_triplet(
                        rgb, gt, pr, task=args.task,
                        save=os.path.join(block_dir, f"triplet_epoch{epoch:04d}.png")
                    )
                    # NEW: “panoptic-ish” layered visualization
                    plot_color_layers(
                        rgb=rgb,
                        gt=gt,
                        prob_map=prob_vis if args.task == "binary" else None,
                        bin_mask=pr      if args.task == "binary" else None,
                        save=os.path.join(block_dir, f"layers_epoch{epoch:04d}.png")
                    )
                except Exception as e:
                    print(f"⚠️ plot_triplet skipped: {e}")

            print(f"  💾 Block save: {block_dir}")

        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"✅ Finished Epoch {epoch}/{args.epochs} | Best mIoU: {best_mIoU:.3f}")

    # ---------------- Final save ----------------
    final_path = os.path.join(args.outdir, "last_model.pth")
    torch.save(model.state_dict(), final_path)
    print(f"💾 Saved final model to {final_path}")


# ---------------- Losses ----------------
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        num = 2*(probs*targets).sum(dim=(1,2,3))
        den = (probs**2 + targets**2).sum(dim=(1,2,3)) + self.eps
        return 1 - (num/den).mean()
    
class CrossModalAdapter(nn.Module):
    """Lightweight cross-modal fusion adapter (optical+radar)."""
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.gate = nn.Sigmoid()
    def forward(self, x1, x2):
        if x1.shape != x2.shape:
            x2 = F.interpolate(x2, size=x1.shape[-2:], mode='bilinear', align_corners=False)
        fused = x1 + self.gate(self.conv(x2)) * x2
        return fused
    
def temporal_masking(x, mask_prob=0.1):
    """Randomly masks a fraction of time steps (for SITS robustness)."""
    if x is None: return None
    B,T,C,H,W = x.shape
    mask = torch.rand(B,T,1,1,1, device=x.device) > mask_prob
    return x * mask.float()
   
class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, eps=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.eps = alpha, beta, gamma, eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        TP = (probs*targets).sum()
        FP = ((1-targets)*probs).sum()
        FN = (targets*(1-probs)).sum()
        tversky = (TP + self.eps) / (TP + self.alpha*FP + self.beta*FN + self.eps)
        return (1 - tversky) ** self.gamma

if __name__ == "__main__":
    """
    EXAMPLES:

    # === PASTIS (recommended, multiclass mapping) ===
    # Folder layout expected:
    #   ROOT/
    #     S1/<tile_id>/time_0.npy, time_1.npy, ...
    #     S2/<tile_id>/time_0.npy, ...
    #     MASKS/<tile_id>.tif    (crop-type labels)
    #
    # Train with S1+S2 fusion, 12 time steps, multiclass:
    # python train_senti_cnet_seg.py --dataset pastis --root "D:/PASTIS" --use_s1 --use_s2 --task multiclass --T 12 --epochs 30 --batch_size 4

    # Binary (treat any nonzero class as crop):
    # python train_senti_cnet_seg.py --dataset pastis --root "D:/PASTIS" --use_s1 --use_s2 --task binary --T 12 --epochs 20

    # === Sen12MS (legacy; no temporal stacks). Fake T=1 is used internally.
    # python train_senti_cnet_seg.py --dataset sen12ms --root "D:/Sen12MS" --seasons ROIs2017_summer --use_s1 --use_s2 --task multiclass
    """
    main()
