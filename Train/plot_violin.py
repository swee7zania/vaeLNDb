import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm  # 用于进度条

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben.csv"
latent_dir = r"D:/aMaster/LNDb_code/Data/Latent_arguement_addclass"
save_dir = r"D:/aMaster/LNDb_code/Results/violin_plot_addclass"
os.makedirs(save_dir, exist_ok=True)

# 读取meta信息
meta_df = pd.read_csv(meta_file)

# 读取所有latent
latent_files = [f for f in os.listdir(latent_dir) if f.endswith("_latent.npy")]

# 创建列表存放所有latent及对应label
latent_list = []
for f in latent_files:
    latent_path = os.path.join(latent_dir, f)
    latent_vec = np.load(latent_path)  # shape = (latent_size,)
    image_name = f.replace("_latent.npy", "")
    label = meta_df.loc[meta_df["original_image"] == image_name, "label"].values[0]
    latent_list.append((image_name, label, latent_vec))

# 转换为DataFrame，每列一个latent维度
all_latents = np.stack([x[2] for x in latent_list], axis=0)  # shape = (num_images, latent_size)
labels = [x[1] for x in latent_list]

# ====== 放大 latent 差异 ======
# 方法 1: 线性放大
scale_factor = 100
all_latents_scaled = all_latents * scale_factor

# # 方法 2: 标准化后放大（推荐）
# scaler = StandardScaler()
# all_latents_scaled = scaler.fit_transform(all_latents) * 10

latent_df = pd.DataFrame(all_latents_scaled)
latent_df["label"] = labels

# 绘制小提琴图
num_latent = all_latents.shape[1]
for dim in tqdm(range(num_latent), desc="Drawing violin plots"):
    plt.figure(figsize=(6, 4))
    sns.violinplot(x="label", y=dim, data=latent_df, inner="quartile")
    plt.title(f"Latent Dimension {dim} (scaled)")
    plt.xlabel("Label")
    plt.ylabel("Latent Value (scaled)")
    save_path = os.path.join(save_dir, f"latent_{dim}_violin_scaled.png")
    plt.savefig(save_path)
    plt.close()

print(f"All scaled violin plots saved to: {save_dir}")
