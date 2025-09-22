import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# 路径配置
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold_orig/Latent_log/fold_0"
shap_save_dir = r"D:/aMaster/LNDb_code/Results_10fold_orig/SHAP_results/fold_0"
os.makedirs(shap_save_dir, exist_ok=True)

# 读标签文件
meta_df = pd.read_csv(meta_file)

# 读所有latent，拼X矩阵
latents = []
valid_indices = []  # 记录能成功加载latent的索引，防止文件缺失导致错乱
for idx, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc="Loading latents"):
    latent_path = os.path.join(latent_dir, f"{row['original_image']}_latent.npy")
    if os.path.exists(latent_path):
        latent_vec = np.load(latent_path)
        latents.append(latent_vec)
        valid_indices.append(idx)
    else:
        print(f"Warning: missing latent file for {row['original_image']}")

X = np.vstack(latents)
print(f"Loaded latent vectors: {X.shape}")

# 对应标签，只取成功加载latent的样本
y = meta_df.loc[valid_indices, 'label'].values

# 训练模型 (示例随机森林)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# SHAP解释
explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# 保存summary图
plt.figure()
shap.summary_plot(shap_values, X, show=False)
plt.savefig(os.path.join(shap_save_dir, "shap_summary_plot.png"))
plt.close()

# 计算重要度，mean(|SHAP value|)
importance = np.abs(shap_values.values).mean(axis=0)
feature_names = [f"latent_{i}" for i in range(X.shape[1])]

df_shap = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values(by="importance", ascending=False)

# 保存CSV
csv_path = os.path.join(shap_save_dir, "latent_feature_importance.csv")
df_shap.to_csv(csv_path, index=False)

print(f"SHAP分析完成，结果保存到 {shap_save_dir}")
