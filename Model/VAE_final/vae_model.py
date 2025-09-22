import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


class VAE(nn.Module):
    def __init__(self, base, latent_size):
        super(VAE, self).__init__()
        self.base = base                           # 通道基数，用于乘倍生成特征图
        self.latent_size = latent_size             # 潜变量维度
        
        self.encoder = nn.Sequential(                     # 输入灰度 CT 图像 (例base=4)   64×64×1
            Conv(1, base, 3, stride=1, padding=1),        # (64-3+2)/1+1=64  Conv1       64x64x4  提取图像的底层特征（边缘、纹理等），从单通道灰度图像转为 4 个 feature maps
            Conv(base, 2*base, 3, stride=1, padding=1),   # 64               Conv2       64x64x8  增强特征表示能力（增加通道数），保持空间不变，提升对复杂模式的感知
            Conv(2*base, 2*base, 3, stride=2, padding=1), # (64-3+2)/2+1=32  Downsample1 32×32×8  第一次空间下采样，减小特征图尺寸，压缩空间维度以获得更大的感受野，通道数保持不变
            Conv(2*base, 2*base, 3, stride=1, padding=1), # 32               Conv3       32×32×8  保持尺寸，继续增强中层特征表达（比如纹理块、边界区域），加深网络
            Conv(2*base, 4*base, 3, stride=2, padding=1), # (32-3+2)/2+1=16  Downsample2 16×16×16 第二次空间下采样，进一步压缩空间信息，通道数加倍，提升语义提取能力
            Conv(4*base, 4*base, 3, stride=1, padding=1), # 16               Conv4       16x16x16 稳定抽象特征（如局部结构、区域轮廓），不改变分辨率
            Conv(4*base, 4*base, 3, stride=2, padding=1), # (16-3+2)/2+1=8   Downsample3 8×8×16   第三次下采样，逐步靠近“潜在空间”表示。空间维度压缩
            nn.Conv2d(4*base, 32*base, 8),                # (8-8+0)/1+1=1    Final Conv  1×1×128  一次性将空间压缩1x1（即完全“flatten”图像）
            nn.GELU()                                     # 最终 提供一个压缩后的、仅包含通道维度的 feature vector（即一个“图像的抽象表示”）
        )
        
        # 在这个 1×1×128 表示上，再接两个 1×1 卷积层：分布生成 mu 和 logvar
        # 然后执行 reparameterization 得到 z，传入解码器。
        self.encoder_mu = nn.Conv2d(32*base, latent_size*base, 1) # (1 - 1)/1 + 1 = 1    ## 32*base = 32*4 = 128  ### 1*512 = 512
        self.encoder_logvar = nn.Conv2d(32*base, latent_size*base, 1)

        self.decoder = nn.Sequential(
             nn.Conv2d(latent_size*base, 32*base, 1),               # Conv1            1×1×128
             ConvTranspose(32*base, 4*base, 8),                     # ConvTranspose1   8x8x16
             Conv(4*base, 4*base, 3, padding=1),                    # Conv3            8x8x16
             ConvUpsampling(4*base, 4*base, 4, stride=2, padding=1),# ConvUpsampling1  16x16x16
             Conv(4*base, 2*base, 3, padding=1),                    # Conv4            16x16x8
             ConvUpsampling(2*base, 2*base, 4, stride=2, padding=1),# ConvUpsampling2  32x32x8        
             Conv(2*base, base, 3, padding=1),                      # Conv5            32x32x4
             ConvUpsampling(base, base, 4, stride=2, padding=1),    # ConvUpsampling3  64x64x4
             nn.Conv2d(base, 1, 3, padding=1),                      # Final Conv       64x64x1
             nn.Sigmoid() #nn.Tanh()
        )
        
    def encode(self, x):
        x = self.encoder(x)
        return self.encoder_mu(x), self.encoder_logvar(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar) 
        eps = torch.randn_like(std) # mean=0 , std=1
        return mu + eps*std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
    
    # Loss function: recon loss + KL divergence + optional SSIM
    # 损失函数：重建误差 + KL散度 + （可选）结构相似性SSIM
    def loss_function(self, recon_x, x, mu, logvar, epoch, params):
        annealing = params['annealing']              # 是否使用KL退火
        beta = params['beta']                        # KL散度系数
        alpha_scalar = params['alpha']               # L1 与 SSIM 的权重因子
        
        batch_size = x.shape[0]
        scale_factor = 1 / (batch_size * self.base)  # 损失缩放因子，按像素均值计算

        # Define the linear annealing function (used to gradually increase the KL loss weight)
        # 定义线性退火函数（用于逐渐增加KL损失权重）
        def linear_annealing(init, fin, step, annealing_steps):
            if annealing_steps == 0:
                return fin
            delta = fin - init
            annealed = min(init + delta * step / annealing_steps, fin)
            return annealed
        
        # Use the annealing function to obtain the KL divergence constraint value C
        # 使用退火函数获取KL散度约束值C
        if annealing == 1:
            C = linear_annealing(0, 1, epoch, 100)
        else:
            C = 0

        # ===== Calculate KL Divergence 计算KL散度 =====
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kld *= scale_factor

        # ===== Calculate Reconstruction Loss 计算重建损失 =====
        l1_loss = nn.L1Loss(reduction='sum')
        recon_loss = l1_loss(recon_x, x) * scale_factor    # 按像素均值归一化


        # ===== Reconstruction index of hybrid SSIM and L1 混合SSIM与L1的重建指标 =====
        ssim_scalar = batch_size
        ssim_loss = 1 - ssim(x, recon_x, data_range=1, nonnegative_ssim=True)
        recon_mix = alpha_scalar * recon_loss + (1 - alpha_scalar) * ssim_loss * ssim_scalar


        # ===== Weighted combination final loss 加权组合最终损失 =====
        beta_norm = (beta * self.latent_size * self.base) / (64 * 64)   # 参考代码的beta_norm（关键修改点）
        beta_vae_loss = recon_mix + beta_norm * (kld - C).abs()               # 总损失 = 重建 + KL偏差
        
        # Only used for analysis, not involved in gradient propagation 仅用于分析，不参与梯度传播
        pure_loss = recon_loss + kld

        # Calculate SSIM score for evaluation 计算SSIM分数用于评估
        ssim_score = ssim(x, recon_x, data_range=1, nonnegative_ssim=True)

        return beta_vae_loss, recon_loss, kld, ssim_score, pure_loss

# Basic convolution block 带GELU+BN的卷积模块
class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(Conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.conv(x)


# Convolutional Transpose Block for upsampling (decoder) 
# 反卷积模块（上采样）
class ConvTranspose(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvTranspose, self).__init__()
        
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.conv(x)

# Convolutional Bilinear Upsampling Block    
#https://distill.pub/2016/deconv-checkerboard/
#  the checkerboard could be reduced by replacing transpose convolutions with bilinear upsampling
# 双线性插值上采样 + 卷积（减少棋盘伪影）
class ConvUpsampling(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvUpsampling, self).__init__()
        
        self.scale_factor = kernel_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(out_channels)
        )
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear')    # 双线性插值
        return self.conv(x)