import os
import numpy as np
from tqdm import tqdm  # 进度条

# ========== 路径配置 ==========
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent/test"
scaled_dir = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent_log/test"
os.makedirs(scaled_dir, exist_ok=True)

# ===== 参数 =====
k = 50  # 控制 x 的缩放
c = 10   # 对整个函数再放大

# ===== 偏移+缩放对数放大函数 =====
def log_scale(x, k=100, c=20):
    """对 x 的每个元素进行偏移+缩放对数放大，保持正负号"""
    y = np.zeros_like(x)
    pos_idx = x >= 0
    neg_idx = x < 0
    y[pos_idx] = c * np.log1p(k * x[pos_idx])
    y[neg_idx] = -c * np.log1p(k * np.abs(x[neg_idx]))
    return y

# ===== 批量处理文件 =====
latent_files = [f for f in os.listdir(latent_dir) if f.endswith("_latent.npy")]

for f in tqdm(latent_files, desc="Scaling latents"):
    latent_path = os.path.join(latent_dir, f)
    latent_vec = np.load(latent_path)
    
    # 偏移+缩放对数放大
    latent_vec_scaled = log_scale(latent_vec, k=k, c=c)
    
    # 保存到新文件夹
    save_path = os.path.join(scaled_dir, f)
    np.save(save_path, latent_vec_scaled)

print(f"All log-scaled latents saved to: {scaled_dir}")
