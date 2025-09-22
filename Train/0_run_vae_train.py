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
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben.csv"
image_dir = r"D:/aMaster/thesis_dataset/LNDb Dataset/Images" 
results_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/vae_resluts/test"
os.makedirs(results_root, exist_ok=True)

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(image_dir, x + ".npy"))

train_df = meta_df[meta_df["data_split"] == "Train"].reset_index(drop=True)
val_df = meta_df[meta_df["data_split"] == "Validation"].reset_index(drop=True)
print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# ========== 固定参数 ==========
params = get_best_hyperparams()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 训练 ==========
latent_train, latent_val = train_vae(
    train_df=train_df,
    val_df=val_df,
    params=params,
    epochs=20,
    fold=0,
    results_path=results_root,
    device=device,
)

print("run complete saved as: ", results_root)
