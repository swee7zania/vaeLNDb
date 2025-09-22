import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV

# ======= 路径配置 =======
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Latent_log/test"
results_root = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/Classifier_XGB/test"
importance_file = r"D:/aMaster/LNDb_code/Results_10fold_GCBlock/SHAP_results/test/latent_feature_importance.csv"
os.makedirs(results_root, exist_ok=True)

# ======= 加载数据 =======
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))

train_df = meta_df[meta_df["data_split"] == "Train"].reset_index(drop=True)
val_df = meta_df[meta_df["data_split"] == "Validation"].reset_index(drop=True)
print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# ======= 从 CSV 自动读取 top50 特征 =======
imp_df = pd.read_csv(importance_file)
top_features = imp_df['feature'].head(50).apply(lambda x: int(x.replace('latent_', ''))).tolist()
print("自动读取 top50 特征索引:", top_features)

# ======= 加载潜变量特征 =======
def load_latents(df, feature_indices):
    X = []
    y = []
    image_names = []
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

X_train, y_train, _ = load_latents(train_df, top_features)
X_val, y_val, val_image_names = load_latents(val_df, top_features)

print(f"Train features shape: {X_train.shape}, Train labels shape: {y_train.shape}")
print(f"Val features shape: {X_val.shape}, Val labels shape: {y_val.shape}")

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val)

# ======= XGBoost 随机搜索调参 =======
print("开始随机搜索 XGBoost 参数...")

param_dist = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.1, 0.2, 0.3],
    'reg_alpha': [0, 0.01, 0.1, 1],
    'reg_lambda': [1, 1.5, 2, 3]
}
# param_dist = {
#     'n_estimators': [100, 300, 500, 800, 1000],
#     'max_depth': [3, 5, 7, 9],
#     'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
#     'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
#     'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
#     'gamma': [0, 0.1, 0.2, 0.3, 0.5],
#     'reg_alpha': [0, 0.01, 0.1, 0.5, 1],
#     'reg_lambda': [1, 1.5, 2, 3, 5]
# }


xgb_clf = xgb.XGBClassifier(eval_metric='logloss', random_state=42)

random_search = RandomizedSearchCV(
    estimator=xgb_clf,
    param_distributions=param_dist,
    n_iter=100,
    scoring='accuracy',
    cv=3,
    verbose=2,
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train_enc)
print("最优参数:", random_search.best_params_)
print("最优交叉验证准确率:", random_search.best_score_)

best_model = random_search.best_estimator_

# ======= 验证集预测 =======
y_pred_prob = best_model.predict_proba(X_val)[:, 1]

# ======= 搜索最佳阈值 =======
thresholds = np.arange(0.1, 0.901, 0.01)
best_thresh = 0.5
best_f1 = 0
for t in thresholds:
    y_pred_t = (y_pred_prob >= t).astype(int)
    f1 = f1_score(y_val_enc, y_pred_t)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t
print(f"最佳阈值: {best_thresh:.2f}, 对应 F1-score: {best_f1:.4f}")

# 用最佳阈值生成最终预测
y_pred_final = (y_pred_prob >= best_thresh).astype(int)

acc = accuracy_score(y_val_enc, y_pred_final)
clf_report = classification_report(y_val_enc, y_pred_final, target_names=[str(c) for c in le.classes_])
print(f"Validation Accuracy: {acc:.4f}")
print("Classification Report:\n", clf_report)

# ======= 保存验证集预测到 CSV =======
val_results_df = pd.DataFrame({
    "original_image": val_image_names,
    "true_label": y_val_enc,
    "pred_prob": y_pred_prob,
    "pred_label": y_pred_final
})
val_results_csv = os.path.join(results_root, "test_predictions.csv")
val_results_df.to_csv(val_results_csv, index=False)
print(f"验证集预测结果已保存到 {val_results_csv}")

# ======= 保存结果 =======
result_txt_path = os.path.join(results_root, "xgb_results_best_threshold.txt")
with open(result_txt_path, "w", encoding="utf-8") as f:
    f.write(f"Validation Accuracy: {acc:.4f}\n")
    f.write(f"Best Threshold: {best_thresh:.2f}\n")
    f.write(f"F1-score at best threshold: {best_f1:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(clf_report)
print(f"结果已保存到 {result_txt_path}")

# ======= 混淆矩阵 =======
cm = confusion_matrix(y_val_enc, y_pred_final)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(results_root, "confusion_matrix_xgb.png"))
plt.close()

# ======= ROC 曲线 =======
fpr, tpr, _ = roc_curve(y_val_enc, y_pred_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0,1], [0,1], color='red', linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "roc_curve_xgb.png"))
plt.close()

# ======= Precision-Recall vs Threshold =======
precision, recall, thresholds_pr = precision_recall_curve(y_val_enc, y_pred_prob)
plt.figure(figsize=(8,6))
plt.plot(thresholds_pr, precision[:-1], label="Precision")
plt.plot(thresholds_pr, recall[:-1], label="Recall")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision and Recall vs Threshold")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "precision_recall_vs_threshold_xgb.png"))
plt.close()

# ======= 保存模型 =======
model_path = os.path.join(results_root, "xgb_top50latent_model.pkl")
joblib.dump(best_model, model_path)
print(f"模型已保存至 {model_path}")
