import os
import numpy as np
from tqdm import tqdm

# ========== 路径配置 ==========
latent_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent"
scaled_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent_log"
os.makedirs(scaled_root, exist_ok=True)

# ===== 参数 =====
k = 50  # 控制 x 的缩放
c = 10  # 对整个函数再放大

# ===== 偏移+缩放对数放大函数 =====
def log_scale(x, k, c):
    """对 x 的每个元素进行偏移+缩放对数放大，保持正负号"""
    y = np.zeros_like(x)
    pos_idx = x >= 0
    neg_idx = x < 0
    y[pos_idx] = c * np.log1p(k * x[pos_idx])
    y[neg_idx] = -c * np.log1p(k * np.abs(x[neg_idx]))
    return y

# ========== 遍历 10 折 ==========
for fold in range(10):
    print(f"\n===== Processing Fold {fold} =====")
    
    latent_dir = os.path.join(latent_root, f"fold_{fold}")
    scaled_dir = os.path.join(scaled_root, f"fold_{fold}")
    os.makedirs(scaled_dir, exist_ok=True)

    # 获取该 fold 的 latent 文件
    latent_files = [f for f in os.listdir(latent_dir) if f.endswith("_latent.npy")]
    
    if len(latent_files) == 0:
        print(f"⚠️ Fold {fold} 没有 latent 文件，跳过")
        continue

    # 批量处理（带进度条）
    for f in tqdm(latent_files, desc=f"Scaling latents (Fold {fold})"):
        latent_path = os.path.join(latent_dir, f)
        latent_vec = np.load(latent_path)

        # 偏移+缩放对数放大
        latent_vec_scaled = log_scale(latent_vec, k=k, c=c)

        # 保存到新文件夹
        save_path = os.path.join(scaled_dir, f)
        np.save(save_path, latent_vec_scaled)

    print(f"Fold {fold} done. Saved in: {scaled_dir}")

print("\n===== 全部完成 =====")
