import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Model.VAE.train_vae import NpyDataset
from Model.VAE.vae_model import VAE 
from config import get_best_hyperparams

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben.csv"
image_dir = r"D:/aMaster/thesis_dataset/LNDb Dataset/Images"
vae_model_path = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/vae_resluts/test/vae_model_fold0.pth"
latent_save_dir = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent/test"
os.makedirs(latent_save_dir, exist_ok=True)

meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(image_dir, x + ".npy"))

# ========== 固定参数 ==========
params = get_best_hyperparams()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建数据集和加载器
dataset = NpyDataset(meta_df, params["HU_UpperBound"], params["HU_LowerBound"])
loader = DataLoader(dataset, batch_size=params["batch_size"], shuffle=False)

# 初始化模型
model = VAE(params["base"], params["latent_size"]).to(device)
checkpoint = torch.load(vae_model_path, map_location=device, weights_only=True)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# 提取latent函数（按batch提取）
def extract_latents_single(model, dataloader, device):
    latents = []
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):  # 有 label 的情况
                imgs = batch[0]
            else:  # 纯图像
                imgs = batch
            imgs = imgs.float().to(device)

            _, mu, _, _ = model(imgs) # 有标签对比学习需要加一个横杠
            mu = mu.view(mu.size(0), -1)  # 展平
            latents.append(mu.cpu().numpy())
    return np.concatenate(latents, axis=0)

# 抽取所有latent
all_latents = extract_latents_single(model, loader, device)

# 按顺序对应保存
for idx, original_image_name in enumerate(meta_df["original_image"]):
    latent_vec = all_latents[idx]
    save_path = os.path.join(latent_save_dir, f"{original_image_name}_latent.npy")
    np.save(save_path, latent_vec)

print(f"All latent vectors saved as: {latent_save_dir}")
