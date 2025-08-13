import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ========== 路径配置 ==========
meta_file = r"D:/aMaster/LNDb_code/Data/Meta/meta_mal_ben.csv"
latent_dir = r"D:/aMaster/LNDb_code/Data/Latent"
results_root = r"D:/aMaster/LNDb_code/Results/rf_resluts"
os.makedirs(results_root, exist_ok=True)

# ========== 加载数据 ==========
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))

train_df = meta_df[meta_df["data_split"] == "Train"].reset_index(drop=True)
val_df = meta_df[meta_df["data_split"] == "Validation"].reset_index(drop=True)
print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# ========== 重要特征索引 ==========
top_features = [
    197, 217, 250, 107, 147, 54, 232, 93, 24, 48,
    14, 22, 127, 196, 174, 160, 223, 34, 103, 41
]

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

# ========== 使用 RandomizedSearchCV 自动调参 ==========
param_distributions = {
    'n_estimators': [100, 200, 300, 400],           # 森林中树的数量
    'max_depth': [None, 10, 20, 30, 40, 50],        # 树的最大深度
    'min_samples_split': [2, 5, 10],                # 内部分裂所需的最小样本数
    'min_samples_leaf': [1, 2, 4],                  # 叶子节点最少样本数
    'max_features': ['sqrt', 'log2', None],         # 每棵树考虑的最大特征数
    'bootstrap': [True, False]                      # 是否有放回抽样
}

rf = RandomForestClassifier(random_state=42)

# 用 RandomizedSearchCV 代替 GridSearchCV
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_distributions,
    n_iter=30,            # 随机搜索次数，可根据速度调整
    cv=3,
    scoring='accuracy',
    n_jobs=-1,            # 使用所有 CPU 核心
    verbose=2,
    random_state=42
)

print("开始超参数搜索 RandomizedSearchCV ...")
random_search.fit(X_train, y_train_enc)

print("最佳参数:", random_search.best_params_)
print("最佳交叉验证准确率: {:.4f}".format(random_search.best_score_))

# 用最优参数训练模型（RandomizedSearchCV 会自动返回最优模型）
model = random_search.best_estimator_

# ========== 验证集预测及评估 ==========
y_pred = model.predict(X_val)
acc = accuracy_score(y_val_enc, y_pred)
clf_report = classification_report(y_val_enc, y_pred, target_names=[str(c) for c in le.classes_])
print(f"Validation Accuracy: {acc:.4f}")
print("Classification Report:\n", clf_report)

# ========== 保存结果到 txt ==========
result_txt_path = os.path.join(results_root, "rf_results.txt")
with open(result_txt_path, "w", encoding="utf-8") as f:
    f.write(f"Best params: {random_search.best_params_}\n\n")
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
plt.savefig(os.path.join(results_root, "confusion_matrix.png"))
plt.close()

# ========== 画 Precision-Recall vs Threshold ==========
y_scores = model.predict_proba(X_val)
if len(le.classes_) == 2:
    pos_label_index = 1  # 根据你的正类标签调整
    precision, recall, thresholds = precision_recall_curve(y_val_enc, y_scores[:, pos_label_index])
    plt.figure(figsize=(8,6))
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision and Recall vs Threshold")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_root, "precision_recall_vs_threshold.png"))
    plt.close()
else:
    print("多分类任务暂不绘制 Precision-Recall vs Threshold 图。")

# ========== 训练/验证损失曲线图示例 ==========
def plot_loss_curve(train_losses, val_losses, save_path):
    plt.figure(figsize=(8,6))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

# ========== 保存模型 ==========
model_path = os.path.join(results_root, "rf_top20latent_model.pkl")
joblib.dump(model, model_path)
print(f"模型已保存至 {model_path}")
