import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold_ECA/Latent/test_log"
results_root = r"D:/aMaster/LNDb_code/Results_10fold_ECA/logic_results/test"
importance_file = r"D:/aMaster/LNDb_code/Results_10fold_ECA/SHAP_results/test/latent_feature_importance.csv"
os.makedirs(results_root, exist_ok=True)

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))

train_df = meta_df[meta_df["data_split"] == "Train"].reset_index(drop=True)
val_df = meta_df[meta_df["data_split"] == "Validation"].reset_index(drop=True)
print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# ========== 从 CSV 自动读取 top20 特征 ==========
imp_df = pd.read_csv(importance_file)

# 提取前 20 个特征名，去掉 'latent_' 前缀得到索引
top_features = imp_df['feature'].head(50).apply(lambda x: int(x.replace('latent_', ''))).tolist()
print("自动读取 top20 特征索引:", top_features)
# ========== 加载潜变量特征 ==========
def load_latents(df, feature_indices):
    X = []
    y = []
    missing_count = 0
    for _, row in df.iterrows():
        latent_path = row["image_path"]
        if os.path.exists(latent_path):
            latent_vec = np.load(latent_path).flatten()
            selected_features = latent_vec[feature_indices]
            X.append(selected_features)
            y.append(row["label"])
        else:
            missing_count += 1
            print(f"Missing latent file: {latent_path}")
    if missing_count > 0:
        print(f"Warning: {missing_count} latent files missing.")
    return np.array(X), np.array(y)

X_train, y_train = load_latents(train_df, top_features)
X_val, y_val = load_latents(val_df, top_features)

print(f"Train features shape: {X_train.shape}, Train labels shape: {y_train.shape}")
print(f"Val features shape: {X_val.shape}, Val labels shape: {y_val.shape}")

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val)

# ========== 训练逻辑回归模型（类别权重自动平衡） ==========
print("开始训练 Logistic Regression ...")
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
model.fit(X_train, y_train_enc)

# ========== 验证集预测及评估 ==========
y_pred = model.predict(X_val)
y_probs = model.predict_proba(X_val)[:, 1]  # 正类概率

acc = accuracy_score(y_val_enc, y_pred)
clf_report = classification_report(y_val_enc, y_pred, target_names=[str(c) for c in le.classes_])
print(f"Validation Accuracy: {acc:.4f}")
print("Classification Report:\n", clf_report)

# ========== 保存结果到 txt ==========
result_txt_path = os.path.join(results_root, "logreg_results.txt")
with open(result_txt_path, "w", encoding="utf-8") as f:
    f.write(f"Validation Accuracy: {acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(clf_report)
print(f"结果已保存到 {result_txt_path}")

# ========== 画混淆矩阵 ==========
cm = confusion_matrix(y_val_enc, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(results_root, "confusion_matrix_logreg.png"))
plt.close()

# ========== 画 ROC 曲线 ==========
fpr, tpr, _ = roc_curve(y_val_enc, y_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "roc_curve_logreg.png"))
plt.close()

# ========== Precision-Recall vs Threshold ==========
precision, recall, thresholds = precision_recall_curve(y_val_enc, y_probs)
plt.figure(figsize=(8,6))
plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision and Recall vs Threshold")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "precision_recall_vs_threshold_logreg.png"))
plt.close()

# ========== 保存模型 ==========
model_path = os.path.join(results_root, "logreg_top20latent_model.pkl")
joblib.dump(model, model_path)
print(f"模型已保存至 {model_path}")
