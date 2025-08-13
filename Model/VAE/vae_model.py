import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


class VAE(nn.Module):
    def __init__(self, base, latent_size):
        super(VAE, self).__init__()
        self.base = base                           # 通道基数，用于乘倍生成特征图
        self.latent_size = latent_size             # 潜变量维度
        self.encoder = nn.Sequential(
            Conv(1, base, 3, stride=1, padding=1),        # 输入：32×32×1，输出：32×32×base (提取底层特征，单通道转多通道)
            Conv(base, 2*base, 3, stride=1, padding=1),   # 32×32×base → 32×32×2*base（增加通道，保持空间尺寸）
            Conv(2*base, 2*base, 3, stride=2, padding=1), # 下采样1，空间尺寸减半：32×32 → 16×16，通道数不变
            Conv(2*base, 2*base, 3, stride=1, padding=1), # 16×16×2*base，保持空间尺寸，增强特征表达
            Conv(2*base, 4*base, 3, stride=2, padding=1), # 下采样2，空间尺寸减半：16×16 → 8×8，通道数加倍
            Conv(4*base, 4*base, 3, stride=1, padding=1), # 8×8×4*base，保持空间尺寸，进一步抽象特征
            # Conv(4*base, 4*base, 3, stride=2, padding=1), # 【注释掉】第三次下采样，8×8 → 4×4，已取消为了适配32×32输入
            nn.Conv2d(4*base, 32*base, 8),                # 8×8卷积核将空间完全压缩到1×1，输出1×1×(32*base)
            nn.GELU()                                     # 非线性激活，得到最终编码的特征向量
        )

        # 在这个 1×1×128 表示上，再接两个 1×1 卷积层：分布生成 mu 和 logvar
        # 然后执行 reparameterization 得到 z，传入解码器。
        self.encoder_mu = nn.Conv2d(32*base, latent_size*base, 1) # (1 - 1)/1 + 1 = 1    ## 32*base = 32*4 = 128  ### 1*512 = 512
        self.encoder_logvar = nn.Conv2d(32*base, latent_size*base, 1)

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_size*base, 32*base, 1),               # 1×1×128
            ConvTranspose(32*base, 4*base, 8),                     # 8×8×16
            Conv(4*base, 4*base, 3, padding=1),                    # 8×8×16
            ConvUpsampling(4*base, 4*base, 4, stride=2, padding=1),# 16×16×16
            Conv(4*base, 2*base, 3, padding=1),                    # 16×16×8
            ConvUpsampling(2*base, 2*base, 4, stride=2, padding=1),# 32×32×8        
            Conv(2*base, base, 3, padding=1),                      # 32×32×4
            nn.Conv2d(base, 1, 3, padding=1),                      # Final Conv 32×32×1
            nn.Sigmoid()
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
        z_flat = z.view(z.size(0), -1)      # flatten -> [B, latent_dim]
        z_norm = F.normalize(z_flat, dim=1)
        return self.decode(z), mu, logvar, z_norm

    def loss_function(self, recon_x, x, mu, logvar, z_norm, epoch, params, labels):
        annealing = params['annealing']              # 是否使用KL退火
        beta = params['beta']                        # KL散度系数
        alpha_scalar = params['alpha']               # L1 与 SSIM 的权重因子
        temperature = params.get('temperature', 0.1)  # SupCon温度系数
    
        batch_size = x.shape[0]
        scale_factor = 1 / (batch_size * self.base)  # 损失缩放因子，按像素均值计算
    
        # ===== Linear annealing for KL =====
        def linear_annealing(init, fin, step, annealing_steps):
            if annealing_steps == 0:
                return fin
            delta = fin - init
            annealed = min(init + delta * step / annealing_steps, fin)
            return annealed
        
        C = linear_annealing(0, 1, epoch, 100) if annealing == 1 else 0
    
        # ===== KL Divergence =====
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) * scale_factor
    
        # ===== Reconstruction Loss =====
        l1_loss = nn.L1Loss(reduction='sum')
        recon_loss = l1_loss(recon_x, x) * scale_factor
        ssim_scalar = batch_size
        ssim_loss = 1 - ssim(x, recon_x, data_range=1, nonnegative_ssim=True)
        recon_mix = alpha_scalar * recon_loss + (1 - alpha_scalar) * ssim_loss * ssim_scalar
    
        # ===== Weighted VAE loss =====
        beta_norm = (beta * self.latent_size * self.base) / (64 * 64)
        beta_vae_loss = recon_mix + beta_norm * (kld - C).abs()
    
        # ===== Supervised Contrastive Loss =====
        supcon_loss = 0.0
        if labels is not None:
            z_norm = F.normalize(z_norm, dim=1)
            device = z_norm.device
            labels = labels.view(-1,1)
            mask = torch.eq(labels, labels.T).float().to(device)
            logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
            mask = mask * logits_mask
            sim_matrix = torch.matmul(z_norm, z_norm.t()) / temperature
            exp_sim = torch.exp(sim_matrix) * logits_mask
            log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
            mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
            supcon_loss = -mean_log_prob_pos.mean()
    
        # ===== Total loss =====
        total_loss = beta_vae_loss + supcon_loss
    
        # ===== Pure loss and SSIM score =====
        pure_loss = recon_loss + kld
        ssim_score = ssim(x, recon_x, data_range=1, nonnegative_ssim=True)
    
        return total_loss, recon_loss, kld, ssim_score, pure_loss, supcon_loss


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