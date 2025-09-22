import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# ======= 路径配置 =======
meta_file = r"D:/aMaster/thesis_dataset/LNDb Dataset/Meta/meta_mal_ben_fold.csv"
latent_dir = r"D:/aMaster/LNDb_code/Results_10fold_ECA/Latent_log/fold_3"
results_root = r"D:/aMaster/LNDb_code/Results_10fold_ECA/Classifier_MLP/fold_3"
importance_file = r"D:/aMaster/LNDb_code/Results_10fold_ECA/SHAP_results/test/latent_feature_importance.csv"
os.makedirs(results_root, exist_ok=True)

# ======= 加载数据 =======
meta_df = pd.read_csv(meta_file)
meta_df["image_path"] = meta_df["original_image"].apply(lambda x: os.path.join(latent_dir, x + "_latent.npy"))
meta_df = meta_df[meta_df["fold"] != -1].reset_index(drop=True)

fold = 3
train_df = meta_df[meta_df["fold"] != fold].reset_index(drop=True)
val_df   = meta_df[meta_df["fold"] == fold].reset_index(drop=True)
print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

# ========== 从 CSV 自动读取 top50 特征 ==========
imp_df = pd.read_csv(importance_file)

# 提取前 50 个特征名，去掉 'latent_' 前缀得到索引
top_features = imp_df['feature'].head(100).apply(lambda x: int(x.replace('latent_', ''))).tolist()
print("自动读取 top20 特征索引:", top_features)

# ========== 加载潜变量特征 ==========
def load_latents(df, feature_indices):
    X, y = [], []
    missing_count = 0
    for _, row in df.iterrows():
        latent_path = row["image_path"]
        if os.path.exists(latent_path):
            latent_vec = np.load(latent_path).flatten()
            X.append(latent_vec[feature_indices])
            y.append(row["label"])
        else:
            missing_count += 1
            print(f"Missing latent file: {latent_path}")
    if missing_count > 0:
        print(f"Warning: {missing_count} latent files missing.")
    return np.array(X, dtype=np.float32), np.array(y)

X_train, y_train = load_latents(train_df, top_features)
X_val, y_val = load_latents(val_df, top_features)
print(f"Train features shape: {X_train.shape}, Train labels shape: {y_train.shape}")
print(f"Val features shape: {X_val.shape}, Val labels shape: {y_val.shape}")

# ========== 标签编码 ==========
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val)

# ========== PyTorch Dataset ==========
train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_enc))
val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val_enc))

# ========== GPU Device ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 计算 pos_weight ==========
classes, counts = np.unique(y_train_enc, return_counts=True)
pos_weight_value = counts[0] / counts[1]  # pos_weight = neg/pos
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)
print("Class counts:", dict(zip(classes, counts)), "pos_weight:", pos_weight_value)

# WeightedRandomSampler 可选
sample_weights = np.array([pos_weight_value if y==1 else 1.0 for y in y_train_enc])
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# ========== 定义 MLP ==========
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(32, 1)
        )
        # self.model = nn.Sequential(
        #     nn.Linear(input_dim, 64),
        #     nn.ReLU(),
        #     nn.Dropout(0.4),
        #     nn.Linear(64, 1)
        # )
    def forward(self, x):
        return self.model(x)

model = MLP(X_train.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# ========== 训练 ==========
num_epochs = 20
best_val_acc = 0.0
best_threshold = 0.5

for epoch in range(num_epochs):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

    # ========== 验证 ==========
    model.eval()
    val_logits = []
    val_labels = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
            logits = model(xb)
            val_logits.append(logits.cpu().numpy())
            val_labels.append(yb.cpu().numpy())
    val_logits = np.vstack(val_logits).flatten()
    val_labels = np.vstack(val_labels).flatten()

    # 阈值搜索
    thresholds = np.linspace(0.001, 0.99, 99)
    best_epoch_acc = 0.0
    best_epoch_threshold = 0.5
    for t in thresholds:
        val_pred_labels = (1 / (1 + np.exp(-val_logits)) >= t).astype(int)
        acc = accuracy_score(val_labels, val_pred_labels)
        if acc > best_epoch_acc:
            best_epoch_acc = acc
            best_epoch_threshold = t

    if best_epoch_acc > best_val_acc:
        best_val_acc = best_epoch_acc
        best_threshold = best_epoch_threshold
        torch.save(model.state_dict(), os.path.join(results_root, "mlp_best_model.pth"))

    print(f"Epoch {epoch+1}/{num_epochs}, Val Acc: {best_epoch_acc:.4f}, Threshold: {best_epoch_threshold:.3f}")

# ========== 保存最终结果 ==========
val_pred_labels = (1 / (1 + np.exp(-val_logits)) >= best_threshold).astype(int)
clf_report = classification_report(val_labels, val_pred_labels, target_names=[str(c) for c in le.classes_])
with open(os.path.join(results_root, "mlp_results.txt"), "w", encoding="utf-8") as f:
    f.write(f"Best Validation Accuracy: {best_val_acc:.4f}, Threshold: {best_threshold:.3f}\n\n")
    f.write(clf_report)
print(f"Results saved to {results_root}")

# ========== 保存预测 CSV ==========
val_df_copy = val_df.copy()
val_df_copy['true_label'] = val_labels
val_df_copy['true_label_enc'] = le.transform(val_df_copy['label'])
val_df_copy['pred_prob'] = 1 / (1 + np.exp(-val_logits))
val_df_copy['pred_label'] = val_pred_labels
val_df_copy.to_csv(os.path.join(results_root, "mlp_val_predictions.csv"), index=False, encoding='utf-8')
print(f"Validation predictions saved to {os.path.join(results_root, 'mlp_val_predictions.csv')}")


# ========== 混淆矩阵 ==========
cm = confusion_matrix(val_labels, val_pred_labels)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(results_root, "confusion_matrix.png"))
plt.close()

# ========== ROC 曲线 ==========
fpr, tpr, _ = roc_curve(val_labels, 1 / (1 + np.exp(-val_logits)))
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_root, "roc_curve.png"))
plt.close()

# ========== Precision-Recall vs Threshold ==========
precision, recall, pr_thresholds = precision_recall_curve(val_labels, 1 / (1 + np.exp(-val_logits)))
plt.figure(figsize=(8,6))
plt.plot(pr_thresholds, precision[:-1], label="Precision")
plt.plot(pr_thresholds, recall[:-1], label="Recall")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision and Recall vs Threshold")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(results_root, "precision_recall_vs_threshold.png"))
plt.close()
