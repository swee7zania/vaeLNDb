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
        train_losses, val_losses, class_train_losses = [], [], []
        ssim_score_list, class_val_losses = [], []
    
        optimiser = optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, mode='min', factor=0.5, patience=20, threshold=0.001, threshold_mode='abs'
        )
    
        counter = 0
    
        for epoch in range(1, epochs + 1):
            # ======== Training ========
            train_loss, ssim_score, kld, class_loss = self.train(model, epoch, epochs, optimiser, train_loader)
            
            # ======== Validation ========
            val_loss, val_ssim, val_class_loss = self.validate(model, epoch, val_loader)
    
            # Scheduler & early stopping
            scheduler.step(train_loss)
            counter = self.early_stopping(counter, train_loss, val_loss, min_delta=1)
    
            if counter > 25:
                print('[VAE Trainer] Early stopping triggered at epoch:', epoch)
                break
    
            if math.isnan(train_loss):
                print('[VAE Trainer] Training stopped due to infinite loss')
                break
    
            # ======== Record losses ========
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            class_train_losses.append(class_loss)
            class_val_losses.append(val_class_loss)
            ssim_score_list.append(ssim_score)
    
        return train_losses, val_losses, ssim_score_list, class_train_losses, class_val_losses

    
    # --------------- Single epoch training function 单个epoch的训练过程 --------------- 
    def train(self, model, epoch, epochs, optimiser, train_loader):
        model.train()
        
        train_loss, beta_train_loss, class_train_loss = 0, 0, 0
        ssim_list = []
        
        print(f'[VAE Trainer] Train Epoch: {epoch} / {epochs}')
        
        for batch_idx, (data, labels) in enumerate(train_loader):  # 修改这里，获取标签
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0 or (batch_idx + 1) == len(train_loader):
                print(f"[VAE Trainer - Batch {batch_idx+1}] In progress...")
            
            data = data.float().to(self.device)
            labels = labels.long().to(self.device)  # 分类标签
            
            optimiser.zero_grad()
            
            recon_batch, mu, logvar, class_logits = model(data)  # 假设 forward 返回分类logits
            
            # loss_function 返回总loss、重建loss、KL、SSIM、纯loss、分类loss
            loss, recon_loss, kld, ssim_score, pure_loss, class_loss = model.loss_function(
                recon_batch, data, mu, logvar, class_logits, labels, epoch, self.params)
            
            ssim_list.append(ssim_score.item())
            
            loss.backward()
            optimiser.step()
            
            train_loss += pure_loss.item()
            beta_train_loss += loss.item()
            class_train_loss += class_loss.item()  # 分类损失累计
            
            if math.isnan(loss):
                break
        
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
        
        # 计算平均值
        train_loss /= len(train_loader.dataset)
        beta_train_loss /= len(train_loader.dataset)
        class_train_loss /= len(train_loader.dataset)
        ssim_mean = np.mean(ssim_list)
        
        return train_loss, ssim_mean, kld, class_train_loss
    
    
    # --------------- Single epoch evaluation function 单个epoch的评估过程 --------------- 
    def validate(self, model, epoch, val_loader):
        model.eval()
        val_loss, beta_val_loss, class_val_loss = 0, 0, 0
        ssim_list = []
        
        with torch.no_grad():
            for i, (data, labels) in enumerate(val_loader):  # 获取标签
                data = data.float().to(self.device)
                labels = labels.long().to(self.device)
                
                # ======== Forward Pass ========
                recon_batch, mu, logvar, class_logits = model(data)  # 假设 forward 返回分类logits
                
                # ======== Loss Calculation ========
                valloss, recon_loss, kld, ssim_score, pure_loss, class_loss = model.loss_function(
                    recon_batch, data, mu, logvar, class_logits, labels, epoch, self.params)
                
                # Accumulate loss and SSIM
                val_loss += pure_loss.item()
                beta_val_loss += valloss.item()
                class_val_loss += class_loss.item()  # 累计分类损失
                ssim_list.append(ssim_score.item())
                
                if math.isnan(valloss):
                    break
        
        # Compute average losses
        val_loss /= len(val_loader.dataset)
        beta_val_loss /= len(val_loader.dataset)
        class_val_loss /= len(val_loader.dataset)
        ssim_mean = np.mean(ssim_list)
        
        return val_loss, ssim_mean, class_val_loss

    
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

        data = torch.load(model_path)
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