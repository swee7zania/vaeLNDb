import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Model.VAE.train_vae import NpyDataset
from Model.VAE.vae_model import VAE 
from config import get_best_hyperparams

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
image_dir = r"D:/aMaster/thesis_dataset/LNDb Dataset/Images"
results_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/vae_resluts"
latent_root  = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent"
os.makedirs(latent_root, exist_ok=True)

meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(image_dir, x + ".npy"))

# 固定参数
params = get_best_hyperparams()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 提取函数（带进度条）
def extract_latents_single(model, dataloader, device):
    latents = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting Latents", leave=False):
            if isinstance(batch, (list, tuple)):  # 有 label
                imgs = batch[0]
            else:
                imgs = batch
            imgs = imgs.float().to(device)

            _, mu, _, _ = model(imgs)
            mu = mu.view(mu.size(0), -1)
            latents.append(mu.cpu().numpy())
    return np.concatenate(latents, axis=0)

# ========== 遍历 10 折 ========== 
for fold in range(10):
    print(f"\n===== Extracting using Fold {fold} model =====")
    
    # 加载对应fold的模型
    vae_model_path = os.path.join(results_root, f"fold_{fold}", f"vae_model_fold{fold}.pth")
    if not os.path.exists(vae_model_path):
        print(f"模型不存在: {vae_model_path}, 跳过该 fold")
        continue

    model = VAE(params["base"], params["latent_size"]).to(device)
    checkpoint = torch.load(vae_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # DataLoader：整个数据集
    dataset = NpyDataset(meta_df, params["HU_UpperBound"], params["HU_LowerBound"])
    loader = DataLoader(dataset, batch_size=params["batch_size"], shuffle=False)

    # 提取latent（显示进度条）
    all_latents = extract_latents_single(model, loader, device)

    # 保存到对应文件夹
    fold_latent_dir = os.path.join(latent_root, f"fold_{fold}")
    os.makedirs(fold_latent_dir, exist_ok=True)

    for idx, original_image_name in enumerate(meta_df["original_image"]):
        latent_vec = all_latents[idx]
        save_path = os.path.join(fold_latent_dir, f"{original_image_name}_latent.npy")
        np.save(save_path, latent_vec)

    print(f"Fold {fold} latent vectors saved in: {fold_latent_dir}")

print("\n===== 全部完成 =====")
