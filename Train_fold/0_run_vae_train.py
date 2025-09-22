import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"  # 限制为单线程
import sys
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Model.VAE.train_vae import train_vae
from config import get_best_hyperparams

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
image_dir = r"D:/aMaster/thesis_dataset/LNDb Dataset/Images"
results_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/vae_resluts"
os.makedirs(results_root, exist_ok=True)

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(image_dir, x + ".npy"))
meta_df = meta_df[meta_df["fold"] != -1].reset_index(drop=True)
# ========== 固定参数 ==========
params = get_best_hyperparams()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 10折交叉验证 ==========
all_results = []

for fold in range(10):
    print(f"\n===== Fold {fold} =====")
    
    # 按 fold 划分
    train_df = meta_df[meta_df["fold"] != fold].reset_index(drop=True)
    val_df   = meta_df[meta_df["fold"] == fold].reset_index(drop=True)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    # 为每一折单独建文件夹
    fold_results_path = os.path.join(results_root, f"fold_{fold}")
    os.makedirs(fold_results_path, exist_ok=True)

    # 训练
    latent_train, latent_val = train_vae(
        train_df=train_df,
        val_df=val_df,
        params=params,
        epochs=20,
        fold=fold,
        results_path=fold_results_path,
        device=device,
    )

    all_results.append({
        "fold": fold,
        "train_size": len(train_df),
        "val_size": len(val_df),
    })

print("\n===== 全部完成 =====")
print(all_results)
print("结果保存在: ", results_root)
