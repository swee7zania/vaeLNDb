import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold/Latent_log/fold_0"
model_path = r"D:/aMaster/LNDb_code/Results_10fold/xgb_results/fold_0/xgb_model.pkl"
importance_file = r"D:/aMaster/LNDb_code/Results_10fold/SHAP_results/fold_0/latent_feature_importance.csv"
results_root = r"D:/aMaster/LNDb_code/Results_10fold/xgb_results/test_results"
os.makedirs(results_root, exist_ok=True)

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))

# 选择 Validation 作为测试集
test_df = meta_df[meta_df["data_split"] == "Validation"].reset_index(drop=True)
print(f"Test size: {len(test_df)}")

# ========== 加载 top20 特征 ==========
imp_df = pd.read_csv(importance_file)
top_features = imp_df['feature'].head(30).apply(lambda x: int(x.replace('latent_', ''))).tolist()
print("使用 top20 特征索引:", top_features)

# ========== 加载潜变量特征 ==========
def load_latents(df, feature_indices):
    X, y, image_names = [], [], []
    missing_count = 0
    for _, row in df.iterrows():
        latent_path = row["image_path"]
        if os.path.exists(latent_path):
            latent_vec = np.load(latent_path).flatten()
            selected_features = latent_vec[feature_indices]
            X.append(selected_features)
            y.append(row["label"])
            image_names.append(row["original_image"])
        else:
            missing_count += 1
            print(f"Missing latent file: {latent_path}")
    if missing_count > 0:
        print(f"Warning: {missing_count} latent files missing.")
    return np.array(X), np.array(y), image_names

X_test, y_test, test_image_names = load_latents(test_df, top_features)

print(f"Test features shape: {X_test.shape}, Test labels shape: {y_test.shape}")

# ========== 加载模型 ==========
xgb_model = joblib.load(model_path)
print(f"模型已加载：{model_path}")

# ========== 测试集预测 ==========
y_probs = xgb_model.predict_proba(X_test)[:, 1]
custom_threshold = 0.5
y_pred = (y_probs >= custom_threshold).astype(int)

# 标签编码器（保证一致性）
le = LabelEncoder()
y_test_enc = le.fit_transform(y_test)

# ========== 评估指标 ==========
acc = accuracy_score(y_test_enc, y_pred)
f1 = f1_score(y_test_enc, y_pred)
clf_report = classification_report(y_test_enc, y_pred, target_names=[str(c) for c in le.classes_])

print(f"Test Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
print("Classification Report:\n", clf_report)

# ========== 保存预测结果 ==========
test_results_df = pd.DataFrame({
    "original_image": test_image_names,
    "true_label": y_test_enc,
    "pred_prob": y_probs,
    "pred_label": y_pred
})
test_results_csv = os.path.join(results_root, "xgb_test_predictions.csv")
test_results_df.to_csv(test_results_csv, index=False)
print(f"测试集预测结果已保存到 {test_results_csv}")

# ========== 混淆矩阵 ==========
cm = confusion_matrix(y_test_enc, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"Confusion Matrix (threshold={custom_threshold})")
plt.tight_layout()
plt.savefig(os.path.join(results_root, "confusion_matrix_xgb_test.png"))
plt.close()

# ========== Precision-Recall vs Threshold ==========
precision, recall, thresholds = precision_recall_curve(y_test_enc, y_probs)
plt.figure(figsize=(8,6))
plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision and Recall vs Threshold (Test Set)")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "precision_recall_vs_threshold_xgb_test.png"))
plt.close()

# ========== ROC ==========
fpr, tpr, _ = roc_curve(y_test_enc, y_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.4f}')
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test Set)")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "roc_curve_xgb_test.png"))
plt.close()
