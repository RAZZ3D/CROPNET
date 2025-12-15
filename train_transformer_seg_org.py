import os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np, random
from monai.losses import DiceCELoss
import time
import torch

from Transformer import Razz3D_TSViT_SCTF
from Latest_Working_V3 import PASTISDataset, pad_collate, compute_metrics, plot_triplet  # reuse existing components

if __name__ == "__main__":
    import torch.multiprocessing
    torch.multiprocessing.freeze_support()

    # --- setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # --- directories ---
    root = r"C:\Users\PC_01\Desktop\Cropnet v2\Datasets\PASTIS-R"                  # ✅ change to your dataset path
    out_dir = os.path.join(os.getcwd(), "Transformer_Outputs")
    os.makedirs(out_dir, exist_ok=True)

    # --- dataset ---
    full = PASTISDataset(root=root, T=12, use_s1=True, use_s2=True, task="multiclass", img_size=128)
    num_total = len(full)
    idxs = np.arange(num_total)
    np.random.seed(42)
    np.random.shuffle(idxs)

    train_end = int(0.8 * num_total)
    val_end   = int(0.9 * num_total)

    train_idxs = idxs[:train_end]
    val_idxs   = idxs[train_end:val_end]
    test_idxs  = idxs[val_end:]

    train_ds = Subset(full, train_idxs)
    val_ds   = Subset(full, val_idxs)
    test_ds  = Subset(full, test_idxs)

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True,  num_workers=4,
                          pin_memory=True, collate_fn=pad_collate)
    val_loader   = DataLoader(val_ds,   batch_size=2, shuffle=False, num_workers=2,
                          pin_memory=True, collate_fn=pad_collate)
    test_loader  = DataLoader(test_ds,  batch_size=2, shuffle=False, num_workers=2,
                          pin_memory=True, collate_fn=pad_collate)

    print(f"🧩 Dataset Split → Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # --- model ---
    sample = full[0]
    in_ch_s2 = sample["s2_ts"].shape[1]; in_ch_s1 = sample["s1_ts"].shape[1]
    model = Razz3D_TSViT_SCTF(num_classes=19, img_size=(12,128,128),
                               s2_channels=in_ch_s2, s1_channels=in_ch_s1).to(device)
    # ----------------------------------------------------
    # 🧮 PARAMETER COUNT (Add this immediately after model creation)
    # ----------------------------------------------------
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_count_millions = param_count / 1e6

    print(f"\n===================================")
    print(f"🧮 Transformer Parameter Count")
    print(f"Total Trainable Parameters: {param_count:,}")
    print(f"Total Parameters (Millions): {param_count_millions:.3f} M")
    print(f"===================================\n")

    
    # --- (NEW) Try to load previous checkpoint ---
    ckpt_path = r"C:\Users\PC_01\Desktop\Cropnet v2\Transformer_Outputs\best_model.pth"
    if os.path.exists(ckpt_path):
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f"✅ Checkpoint loaded successfully from: {ckpt_path}")
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
    else:
        print("ℹ️ No previous checkpoint found, starting from scratch.")

    # --- loss & optimizer ---
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    dice = DiceCELoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type)

    # --- training loop ---
    epochs = 1
    best_miou = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}")
        for b in loop:
            s1 = b["s1_ts"].to(device); s2 = b["s2_ts"].to(device); y = b["mask"].to(device).long()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type):
                preds = model(s2, s1)
                if preds.shape[-2:] != y.shape[-2:]:
                    preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)
                loss = 0.7 * ce(preds, y) + 0.3 * dice(preds, y.unsqueeze(1))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            running += loss.item()
            loop.set_postfix(loss=f"{running/(loop.n+1e-6):.4f}")
        print(f"Train Loss: {running/len(train_loader):.4f}")

        # --- validation ---
        model.eval()
        val_loss = 0.0
        all_pred, all_gt = [], []

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Validation {epoch}", leave=False)
            for b in val_loop:
                s1 = b["s1_ts"].to(device)
                s2 = b["s2_ts"].to(device)
                y  = b["mask"].to(device).long()

                preds = model(s2, s1)
                preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)

                # compute val loss
                loss_val = 0.7 * ce(preds, y) + 0.3 * dice(preds, y.unsqueeze(1))
                val_loss += loss_val.item()

                pred_cls = preds.argmax(1).cpu().numpy()
                all_pred.append(pred_cls)
                all_gt.append(y.cpu().numpy())

                val_loop.set_postfix(loss=f"{val_loss/(len(all_pred)+1e-6):.4f}")
        # === ✅ FIXED VALIDATION METRICS BLOCK ===
        val_loss /= len(val_loader)

        # --- concatenate safely ---
        y_true = np.concatenate([gt.reshape(-1) for gt in all_gt])
        y_pred = np.concatenate([pr.reshape(-1) for pr in all_pred])

        # --- compute metrics ---
        miou, iou_per, cm, mae, r2, mean_err, acc = compute_metrics(y_true, y_pred, "multiclass")
        print(f"Val Loss={val_loss:.4f} | mIoU={miou:.3f} | Acc={acc:.3f} | MAE={mae:.4f} | R²={r2:.4f}")

        # --- plot confusion matrix once ---
        from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
        import matplotlib.pyplot as plt, seaborn as sns, pandas as pd, numpy as np

        CLASS_NAMES = [
            "Background", "Meadow", "Soft winter wheat", "Corn", "Winter barley",
            "Winter rapeseed", "Spring barley", "Sunflower", "Grapevine", "Beet",
            "Winter triticale", "Winter durum wheat", "Fruits/veg/flowers",
            "Potatoes", "Leguminous fodder", "Soybeans", "Orchard",
            "Mixed cereal", "Sorghum"
        ]
        NUM_CLASSES = len(CLASS_NAMES)

        cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = np.nan_to_num(cm_norm)

        plt.figure(figsize=(11, 9))
        sns.heatmap(cm_norm, cmap="Greys", annot=True, fmt=".2f",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=0.3, linecolor="black", annot_kws={"size": 6})
        plt.title(f"Validation Confusion Matrix – Epoch {epoch}", fontsize=14, weight='bold')
        plt.xlabel("Predicted Class"); plt.ylabel("True Class")
        plt.xticks(rotation=65, ha='right', fontsize=8); plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"val_confusion_matrix_bw_epoch{epoch:03d}.png"), dpi=300)
        plt.close()

        # --- PRF curves ---
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=np.arange(NUM_CLASSES), zero_division=0
        )
        plt.figure(figsize=(10, 5))
        plt.plot(precision, label="Precision")
        plt.plot(recall, label="Recall")
        plt.plot(f1, label="F1-score")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"val_PRF_curve_epoch{epoch:03d}.png"), dpi=300)
        plt.close()

        print(f"✅ Saved confusion matrix & PRF curve for Epoch {epoch}")

        # === METRIC TABLE EXPORT ===
        df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Precision": np.round(precision * 100, 2),
            "Recall": np.round(recall * 100, 2),
            "F1": np.round(f1 * 100, 2)
        })
        csv_path = os.path.join(out_dir, f"val_metrics_epoch{epoch:03d}.csv")
        df.to_csv(csv_path, index=False)
        print(f"✅ Saved clean validation visualizations → {out_dir}")

        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pth"))
            print("✅ Saved best model")

        # --- visualization (random validation tile each epoch) ---
        import random
        rand_idx = random.randint(0, len(val_ds) - 1)
        sample = val_ds[rand_idx]

        s1 = sample["s1_ts"].unsqueeze(0).to(device)
        s2 = sample["s2_ts"].unsqueeze(0).to(device)
        gt = sample["mask"].cpu().numpy()

        with torch.no_grad():
            preds = model(s2, s1)
            preds = F.interpolate(preds, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            pr = preds.argmax(1).cpu().numpy()[0]

        # Prepare Sentinel-2 RGB
        s2_np = sample["s2_ts"].cpu().numpy()          # [T,C,H,W]
        rgb = np.median(s2_np, axis=0)[:3]             # first 3 bands (B2,B3,B4)
        rgb = np.transpose(rgb, (1, 2, 0))             # CHW → HWC
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

        # Prepare Sentinel-1 grayscale
        s1_np = sample["s1_ts"].cpu().numpy()
        s1_mean = np.mean(s1_np, axis=0)               # temporal mean
        s1_gray = np.mean(s1_mean, axis=0)             # combine VV & VH
        s1_gray = (s1_gray - s1_gray.min()) / (s1_gray.max() - s1_gray.min() + 1e-8)

        plot_triplet(s1_gray, rgb, gt, pr, task="multiclass",
                    save=os.path.join(out_dir, f"triplet_epoch{epoch:03d}.png"))
        print(f"🖼️ Saved random validation tile → triplet_epoch{epoch:03d}.png")
    # ============================================================
    # === FINAL TEST EVALUATION AFTER TRAINING ===================
    # ============================================================
    print("\n=== 🧪 Final Test Evaluation ===")
    model.eval()
    miou_sum, acc_sum, mae_sum, r2_sum = 0, 0, 0, 0

    with torch.no_grad():
        for b in tqdm(test_loader, desc="Testing"):
            s1 = b["s1_ts"].to(device)
            s2 = b["s2_ts"].to(device)
            y  = b["mask"].to(device).long()

            preds = model(s2, s1)
            preds = F.interpolate(preds, size=y.shape[-2:], mode="bilinear", align_corners=False)
            preds_cls = preds.argmax(1).cpu().numpy()
            y_np = y.cpu().numpy()

            # compute metrics (tuple form)
            m, _, _, mae_i, r2_i, _, a = compute_metrics(y_np, preds_cls, "multiclass")

            miou_sum += float(m)
            acc_sum  += float(a)
            mae_sum  += float(mae_i)
            r2_sum   += float(r2_i)

    n = len(test_loader)
    print(f"\n📊 Final Test Metrics\nmIoU = {miou_sum/n:.3f}\nAcc  = {acc_sum/n:.3f}\nMAE  = {mae_sum/n:.4f}\nR²   = {r2_sum/n:.3f}")
    
    # ============================================================
    # === FINAL INFERENCE ON SPECIFIC PATCH_ID = 10212 ============
    # ============================================================

    print("\n==============================")
    print(" Running inference on PATCH_ID = 10212")
    print("==============================\n")

    TARGET_PATCH = 10212

    # ---- Load dataset again or reuse the existing one ----
    # Your dataset already exists as "full" in the script
    # So we search inside it:

    target_index = None
    for i in range(len(full)):
        if int(full.tile_ids[i]) == TARGET_PATCH:
            target_index = i
            break

    if target_index is None:
        raise RuntimeError(f"PATCH_ID {TARGET_PATCH} not found in dataset!")

    print(f"✔ Found PATCH_ID {TARGET_PATCH} at dataset index {target_index}")

    sample = full[target_index]

    s1 = sample["s1_ts"].unsqueeze(0).to(device) if "s1_ts" in sample else None
    s2 = sample["s2_ts"].unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(s2, s1) if s1 is not None else model(s2)
        # ----------------------------------------------
        # TIME THE INFERENCE FOR THIS SPECIFIC PATCH
        # ----------------------------------------------
        torch.cuda.synchronize() if device.type == "cuda" else None
        t0 = time.time()

        with torch.no_grad():
            preds = model(s2, s1) if s1 is not None else model(s2)

        torch.cuda.synchronize() if device.type == "cuda" else None
        t1 = time.time()

        inference_time_sec = t1 - t0
        print(f"⏱ Inference time for PATCH_ID {TARGET_PATCH}: {inference_time_sec:.6f} seconds")

        # Continue with interpolation and mask extraction
        preds = torch.nn.functional.interpolate(
            preds, size=sample["mask"].shape[-2:], mode="bilinear", align_corners=False
        )
        pred_cls = preds.argmax(1).squeeze().cpu().numpy()

        preds = torch.nn.functional.interpolate(
            preds, size=sample["mask"].shape[-2:], mode="bilinear", align_corners=False
        )
        pred_cls = preds.argmax(1).squeeze().cpu().numpy()

    gt = sample["mask"].cpu().numpy()

    # =========================
    # CLEAN SIDE-BY-SIDE VISUALIZATION (RGB | GT | Transformer Pred)
    # =========================

    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import numpy as np

    # PASTIS Official Color Map
    PASTIS_COLORS = np.array([
        [0, 0, 0],
        [69, 117, 180],
        [116, 173, 209],
        [171, 217, 233],
        [224, 243, 248],
        [254, 224, 144],
        [253, 174, 97],
        [244, 109, 67],
        [215, 48, 39],
        [165, 0, 38],
        [0, 104, 55],
        [26, 152, 80],
        [102, 194, 164],
        [178, 226, 226],
        [217, 239, 139],
        [255, 255, 191],
        [254, 224, 139],
        [253, 174, 97],
        [244, 109, 67],
        [215, 48, 39],
    ]) / 255.0
    cmap = ListedColormap(PASTIS_COLORS)

    # --- Extract RGB from timestep 32 ---
    t = 32
    s2_np = sample["s2_ts"].numpy()

    if t >= s2_np.shape[0]:
        t = s2_np.shape[0] - 1

    rgb = s2_np[t, [3,2,1]]       # R,G,B bands
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6)
    rgb = np.transpose(rgb, (1,2,0))   # CHW → HWC

    # --- Create clean side-by-side figure ---
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    plt.subplots_adjust(wspace=0, hspace=0)
    fig.patch.set_facecolor('white')

    # RGB
    ax[0].imshow(rgb)
    ax[0].axis("off")

    # Ground Truth
    ax[1].imshow(gt, cmap=cmap, vmin=0, vmax=19)
    ax[1].axis("off")

    # Transformer prediction
    ax[2].imshow(pred_cls, cmap=cmap, vmin=0, vmax=19)
    ax[2].axis("off")

    plt.margins(0, 0)
    plt.tight_layout(pad=0)
    plt.show()
    # ===============================
    # SAVE PNG FOR PATCH 10212
    # ===============================

    save_path = os.path.join(out_dir, f"transformer_patch_{TARGET_PATCH}_visual.png")

    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)

    print(f"📁 Saved transformer visualization for Patch {TARGET_PATCH} → {save_path}")


