import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score
import joblib

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold/Latent_log/fold_9"
results_root = r"D:/aMaster/LNDb_code/Results_10fold/xgb_results/fold_9"
importance_file = r"D:/aMaster/LNDb_code/Results_10fold/SHAP_results/fold_0/latent_feature_importance.csv"
model_path = os.path.join(results_root, "xgb_model.pkl")

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))
meta_df = meta_df[meta_df["fold"] != -1].reset_index(drop=True)

fold = 9
train_df = meta_df[meta_df["fold"] != fold].reset_index(drop=True)

# ========== 读取 top 特征 ==========
imp_df = pd.read_csv(importance_file)
top_features = imp_df['feature'].head(35).apply(lambda x: int(x.replace('latent_', ''))).tolist()

# ========== 特征加载函数 ==========
def load_latents(df, feature_indices):
    X, y = [], []
    for _, row in df.iterrows():
        latent_vec = np.load(row["image_path"]).flatten()
        X.append(latent_vec[feature_indices])
        y.append(row["label"])
    return np.array(X), np.array(y)

X_train, y_train = load_latents(train_df, top_features)

# 标签编码
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)

# ========== 读取已保存模型 ==========
xgb_model = joblib.load(model_path)

# ========== 在训练集上预测 ==========
y_train_probs = xgb_model.predict_proba(X_train)[:, 1]
custom_threshold = 0.5
y_train_pred = (y_train_probs >= custom_threshold).astype(int)

train_acc = accuracy_score(y_train_enc, y_train_pred)
train_f1  = f1_score(y_train_enc, y_train_pred)
train_report = classification_report(y_train_enc, y_train_pred, target_names=[str(c) for c in le.classes_])

print(f"训练集 Accuracy: {train_acc:.4f}")
print(f"训练集 F1-score: {train_f1:.4f}")
print("训练集 Classification Report:\n", train_report)

# ========== 保存训练集结果 ==========
train_results_path = os.path.join(results_root, "train_results.txt")
with open(train_results_path, "w", encoding="utf-8") as f:
    f.write(f"Custom Threshold: {custom_threshold}\n")
    f.write(f"Train Accuracy: {train_acc:.4f}\n")
    f.write(f"Train F1-score: {train_f1:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(train_report)

print(f"训练集结果已保存到 {train_results_path}")
