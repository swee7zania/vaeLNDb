import os
import math
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

# Trainer class handles model training, validation, early stopping, and result saving
# Trainer类负责模型的训练、验证、早停和结果保存
class Trainer:
    def __init__(self, params, device, results_path, model):
        self.params = params    # Store hyperparameters 存储超参数
        self.device = device    # Set computation device 设置计算设备
        self.results_path = results_path    # Path to save results 保存结果路径
        self.model = model      # VAE model 实例化的VAE模型
        self.sample_shape = (12, params["latent_size"] * params["base"], 1, 1)
    
    
    # --------------- Main training function 主训练函数 --------------- 
    def train_model(self, model, lr, epochs, train_loader, val_loader):
        # Store loss and SSIM scores 存储损失和SSIM
        train_losses, val_losses, ssim_score_list = [], [], []
        # Use Adam optimizer 使用Adam优化器
        optimiser = optim.Adam(model.parameters(), lr=lr)
        # Reduce LR if validation loss plateaus 学习率调度器：验证损失不下降则降低学习率
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=20, 
                                                               threshold=0.001, threshold_mode='abs')
        # For early stopping 早停计数器
        counter = 0
        
        # Train model over several epochs 在多个epoch上训练模型
        for epoch in range(1, epochs + 1):
            # Train for one epoch and evaluate 训练一个epoch并评估
            train_loss, ssim_score, kld = self.train(model, epoch, epochs, optimiser, train_loader)
            val_loss, val_ssim = self.validate(model, epoch, val_loader)
            
            # Update LR based on train loss 根据训练损失更新学习率
            scheduler.step(train_loss)
            counter = self.early_stopping(counter, train_loss, val_loss, min_delta=1)
            
            # If the training is stopped early due to continuous overfitting or loss is NaN
            # 连续过拟合或损失为NaN则提前停止训练
            if counter > 25:
                print('[VAE Trainer] Early stopping triggered at epoch:', epoch)
                break

            if math.isnan(train_loss):
                print('[VAE Trainer] Training stopped due to infinite loss')
                break
            
            # Record metrics 记录训练指标
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            ssim_score_list.append(ssim_score)
        
        return train_losses, val_losses, ssim_score_list
    
    
    # --------------- Single epoch training function 单个epoch的训练过程 --------------- 
    def train(self, model, epoch, epochs, optimiser, train_loader):
        model.train()
        train_loss, beta_train_loss, supcon_total = 0, 0, 0
        ssim_list = []
    
        print(f'[VAE Trainer] Train Epoch: {epoch} / {epochs}')

        for batch_idx, (data, labels) in enumerate(train_loader):
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0 or (batch_idx + 1) == len(train_loader):
                print(f"[VAE Trainer - Batch {batch_idx+1}] In progress...")
    
            data = data.float().to(self.device)
            labels = labels.long().to(self.device)
    
            optimiser.zero_grad()
            recon_batch, mu, logvar, z_norm = model(data)
    
            loss, recon_loss, kld, ssim_score, pure_loss, supcon_loss = model.loss_function(
                recon_batch, data, mu, logvar, z_norm, epoch, self.params, labels
            )
    
            loss.backward()
            optimiser.step()
    
            # 记录
            train_loss += pure_loss.item()
            beta_train_loss += loss.item()
            supcon_total += supcon_loss.item() if isinstance(supcon_loss, torch.Tensor) else 0
            ssim_list.append(ssim_score.item())
    
        print(f"Epoch {epoch} | Recon+KL Loss: {train_loss/len(train_loader):.4f} | "
              f"Beta VAE Loss: {beta_train_loss/len(train_loader):.4f} | "
              f"SupCon Loss: {supcon_total/len(train_loader):.4f} | "
              f"Avg SSIM: {sum(ssim_list)/len(ssim_list):.4f}")

            # if math.isnan(loss):
            #     break
        
        # Visualize real, reconstructed, and generated images 可视化真实图像、重建图像和合成图像
        if((epoch%50==1) or (epoch < 5) or (epoch==epochs-1)):
            # print('12 Real Images')
            img_grid = make_grid(data[:12], nrow=4, padding=4, pad_value=-1)
            plt.figure(figsize=(10,5))
            plt.imshow(img_grid[0].detach().cpu())
            plt.axis('off')
            plt.savefig(self.results_path + "/" + "visualise_real" + str(epoch) + '.png')
            plt.close()
            # plt.show()

            # print('12 Reconstructed Images')
            img_grid = make_grid(recon_batch[:12], nrow=4, padding=4, pad_value=-1)
            plt.figure(figsize=(10,5))
            plt.imshow(img_grid[0].detach().cpu())
            plt.axis('off')
            plt.savefig(self.results_path + "/" + "visualise_reconstructed" + str(epoch) + '.png')
            plt.close()
            # plt.show()

            # print('12 Synthetic Images')
            sample = torch.randn(self.sample_shape).to(self.device)
            recon_rand_sample = model.decode(sample)
            img_grid = make_grid(recon_rand_sample[:12], nrow=4, padding=4, pad_value=-1)
            plt.imshow(img_grid[0].detach().cpu())
            plt.axis('off')
            plt.savefig(self.results_path + "/" + "visualise_synthetic" + str(epoch) + '.png')
            plt.close()
            # plt.show()
        
        # Compute average losses 计算平均损失
        train_loss /= len(train_loader.dataset)
        beta_train_loss /= len(train_loader.dataset)
        # Compute mean SSIM 计算平均SSIM
        ssim_mean = np.mean(ssim_list)
        
        # print('====> Epoch {}: Average Train Loss: {:.4f}'.format(epoch, train_loss))
        # print('====> Average Beta Train Loss: {:.4f}'.format(beta_train_loss))
        # print('====> Average Train SSIM: {:.4f}'.format(ssim_mean))

        return train_loss, ssim_mean, kld
    # Model evaluation function 模型评估函数
    
    
    # --------------- Single epoch evaluation function 单个epoch的评估过程 --------------- 
    def validate(self, model, epoch, val_loader):
        # Set model to evaluation mode 启用评估模式
        model.eval()
        # Initialize accumulators 初始化损失和SSIM的累加器
        val_loss, beta_val_loss = 0, 0
        ssim_list = []
        
        # Disable gradient calculation for evaluation
        # 在评估模式下禁用梯度计算以节省显存并提升推理效率
        with torch.no_grad():
            # Loop through val data 遍历整个测试集
            for i, (data, labels) in enumerate(val_loader):
                data = data.float().to(self.device)
                labels = labels.to(self.device)
                
                # ======== Forward Pass ========
                recon_batch, mu, logvar, z_norm = model(data)
                
                # ======== Loss Calculation ========
                valloss, recon_loss, kld, ssim_score, pure_loss, supcon_loss = model.loss_function(
                    recon_batch, data, mu, logvar, z_norm, epoch, self.params, labels
                )
                
                # Accumulate loss and SSIM
                val_loss += pure_loss.item()
                beta_val_loss += valloss.item()
                ssim_list.append(ssim_score.item())

                if math.isnan(valloss):
                    break
        
        # Normalize loss by total number of samples
        # 将累加的总损失除以测试样本数量，得到平均损失
        val_loss /= len(val_loader.dataset)
        beta_val_loss /= len(val_loader.dataset)
        ssim_mean = np.mean(ssim_list)
        
        # Print evaluation results 打印评估指标
        # print('====> Pure Val Loss: {:.4f}'.format(val_loss))
        # print('====> Beta Val Loss: {:.4f}'.format(beta_val_loss))
        # print('====> Average Val SSIM: {:.4f}'.format(ssim_mean))
        
        return val_loss, ssim_mean
    
    # Early stopping logic 简单早停机制
    def early_stopping(self, counter, train_loss, val_loss, min_delta):
        # 如果测试损失明显高于训练损失
        # If the val loss is significantly higher than the training loss
        if (val_loss - train_loss) > min_delta:
            counter += 1
            if counter % 5 == 0:
                print('Early Stopping Counter At:', counter)  
        return counter
    
    # Plot training and val loss curves 绘制训练和测试损失曲线
    def plot_results(self, filename, model_path):  
        # Skip if model file not found 如果模型文件不存在，则跳过绘图
        if not os.path.exists(model_path):
            print(f"[VAE Trainer] Data file {model_path} not found. Skipping plot generation.")
            return

        data = torch.load(model_path, weights_only=True)
        loss = data["train_losses"]
        val_loss = data["val_losses"]
        
        # Remove first epoch 去除第一轮数据
        loss = loss[1:]
        val_loss = val_loss[1:]
        
        fig, ax1 = plt.subplots()
        plt.plot(loss, 'm', label = 'train loss')    # 训练损失曲线
        plt.plot(val_loss, 'g', label = 'val loss')    # 测试损失曲线
        plt.yscale("log")                               # 使用对数坐标轴
        plt.legend(loc='lower right')                   # 图例位置
        plt.xlabel('epoch')                             # 横轴：轮数
        plt.ylabel('loss')                              # 纵轴：损失
        plt.title('Training and validation loss')       # 图标题
        fig.savefig(os.path.join(self.results_path, filename))
        plt.show()
        plt.close()