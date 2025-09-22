import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm  # 进度条

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_fold/Latent/fold_0"
save_dir = r"D:/aMaster/LNDb_code/Results_fold/violin_plot/fold0_nolog"
# save_dir = r"D:/aMaster/LNDb_code/Results/violin_plot_addclass_log_onlyval"
os.makedirs(save_dir, exist_ok=True)

# ===== 参数 =====
k = 50  # 控制 x 的缩放
c = 10   # 对整个函数再放大

# ===== 读取meta信息 =====
meta_df = pd.read_csv(meta_file)

val_meta = meta_df[meta_df["fold"] == 0]
# val_meta = meta_df[meta_df["data_split"] == "Train"]
# val_meta = meta_df[meta_df["data_split"] == "Validation"]

# ===== 读取验证集 latent =====
latent_files = [f for f in os.listdir(latent_dir) if f.endswith("_latent.npy")]

latent_list = []
for f in latent_files:
    image_name = f.replace("_latent.npy", "")
    if image_name in val_meta["original_image"].values:
        latent_path = os.path.join(latent_dir, f)
        latent_vec = np.load(latent_path)  # shape = (latent_size,)
        label = val_meta.loc[val_meta["original_image"] == image_name, "label"].values[0]
        latent_list.append((image_name, label, latent_vec))

# 转换为数组
if len(latent_list) == 0:
    raise ValueError("No validation latent found! Check your split column or latent files.")

all_latents = np.stack([x[2] for x in latent_list], axis=0)  # shape = (num_val_images, latent_size)
labels = [x[1] for x in latent_list]

# ====== 偏移 + 缩放对数放大函数 ======
def log_scale(x, k=100, c=20):
    """对 x 的每个元素进行偏移+缩放对数放大，保持正负号"""
    y = np.zeros_like(x)
    pos_idx = x >= 0
    neg_idx = x < 0
    y[pos_idx] = c * np.log1p(k * x[pos_idx])
    y[neg_idx] = -c * np.log1p(k * np.abs(x[neg_idx]))
    return y

# all_latents_scaled = log_scale(all_latents, k=k, c=c)
all_latents_scaled = all_latents
                               
# 转换为 DataFrame
latent_df = pd.DataFrame(all_latents_scaled)
latent_df["label"] = labels

# ===== 绘制小提琴图 =====
num_latent = all_latents.shape[1]
for dim in tqdm(range(num_latent), desc="Drawing violin plots"):
    plt.figure(figsize=(6, 4))
    sns.violinplot(x="label", y=dim, data=latent_df, inner="quartile")
    plt.title(f"Validation Latent Dimension {dim} (log-scaled)")
    plt.xlabel("Label")
    plt.ylabel("Latent Value (log-scaled)")
    save_path = os.path.join(save_dir, f"latent_{dim}_violin_val_log_scaled.png")
    plt.savefig(save_path)
    plt.close()

print(f"All log-scaled violin plots for validation set saved to: {save_dir}")
