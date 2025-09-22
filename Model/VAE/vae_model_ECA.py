# vae_model_ECA.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim

# ===== ECA + Spatial Attention =====
class AdvancedECA(nn.Module):
    """
    加强版 ECA：
      - 动态 kernel size：k = odd(round(|log2(C)/gamma + b|))
      - 双统计量：GAP + GMP
      - 门控残差：alpha_c, alpha_s（可学习，初始 0）
      - 温度缩放：tau 控制 sigmoid 平滑度
      - 可选轻量空间引导：2->1 的 7x7 conv（avg/max 空间图）
    """
    def __init__(self, channels, gamma=2, b=1, use_spatial=True, tau=1.25):
        super().__init__()
        self.channels = channels
        self.use_spatial = use_spatial
        self.tau = tau

        # ---- 动态核大小（固定于模块实例）----
        t = int(abs(math.log2(channels) / gamma + b))
        k = t if t % 2 else t + 1
        k = max(1, k)  # 至少为1
        self.eca_conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

        # ---- 门控系数（可学习，初始 0 -> 训练早期不扰动）----
        self.alpha_c = nn.Parameter(torch.zeros(1))   # 通道门
        self.alpha_s = nn.Parameter(torch.zeros(1))   # 空间门

        # ---- 轻量空间注意力（可选）----
        if use_spatial:
            # 用 CBAM 的思路：avg/max 空间图 -> concat -> 7x7 conv -> 1 通道 mask
            self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        # ===== 通道注意力（双统计量）=====
        # GAP + GMP -> [B,C,1,1]，拼在“长度”维度上等价于相加，这里直接相加更省事
        gap = F.adaptive_avg_pool2d(x, 1)  # [B,C,1,1]
        gmp = F.adaptive_max_pool2d(x, 1)  # [B,C,1,1]
        y = gap + gmp                      # [B,C,1,1]

        # ECA 1D 卷积（通道交互）
        y1d = y.squeeze(-1).transpose(-1, -2)              # [B,1,C]
        y1d = self.eca_conv(y1d)                           # [B,1,C]
        # 温度缩放的 sigmoid，避免过饱和
        ch_attn = torch.sigmoid(y1d / self.tau).transpose(-1, -2).unsqueeze(-1)  # [B,C,1,1]

        # 门控通道增强：x + αc * (x * ch_attn)
        out = x + self.alpha_c * (x * ch_attn)

        # ===== 可选：轻量空间引导 =====
        if self.use_spatial:
            # 2 通道输入：avg & max 空间图
            avg_map = torch.mean(out, dim=1, keepdim=True)
            max_map, _ = torch.max(out, dim=1, keepdim=True)
            s = torch.cat([avg_map, max_map], dim=1)  # [B,2,H,W]
            s = torch.sigmoid(self.spatial_conv(s))   # [B,1,H,W]
            out = out + self.alpha_s * (out * s)

        return out

# ===== VAE with Balanced ECASpatial =====
class VAE(nn.Module):
    def __init__(self, base, latent_size, num_classes=2):
        super(VAE, self).__init__()
        self.base = base
        self.latent_size = latent_size
        self.num_classes = num_classes

        # -------- Encoder --------
        self.encoder = nn.Sequential(
            Conv(1, base, 3, stride=1, padding=1),                # stage 1
            AdvancedECA(base, use_spatial=True),          # full ECA+Spatial

            Conv(base, 2*base, 3, stride=1, padding=1),           # stage 2
            AdvancedECA(2*base, use_spatial=True),        # full ECA+Spatial

            Conv(2*base, 2*base, 3, stride=2, padding=1),
            Conv(2*base, 2*base, 3, stride=1, padding=1),
            AdvancedECA(2*base, use_spatial=False),       # only ECA (no spatial)

            Conv(2*base, 4*base, 3, stride=2, padding=1),         # stage 3
            Conv(4*base, 4*base, 3, stride=1, padding=1),
            AdvancedECA(4*base, use_spatial=False),       # only ECA

            Conv(4*base, 4*base, 3, stride=2, padding=1),
            nn.Conv2d(4*base, 32*base, 8),
            nn.GELU()
        )

        # 均值与方差
        self.encoder_mu = nn.Conv2d(32*base, latent_size*base, 1)
        self.encoder_logvar = nn.Conv2d(32*base, latent_size*base, 1)

        # -------- Decoder --------
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_size*base, 32*base, 1),
            ConvTranspose(32*base, 4*base, 8),

            Conv(4*base, 4*base, 3, padding=1),
            AdvancedECA(4*base, use_spatial=False),       # 对称 only ECA

            ConvUpsampling(4*base, 4*base, 4, stride=2, padding=1),
            Conv(4*base, 2*base, 3, padding=1),
            AdvancedECA(2*base, use_spatial=True),        # 对称 full

            ConvUpsampling(2*base, 2*base, 4, stride=2, padding=1),
            Conv(2*base, base, 3, padding=1),
            AdvancedECA(base, use_spatial=True),          # 对称 full

            ConvUpsampling(base, base, 4, stride=2, padding=1),
            nn.Conv2d(base, 1, 3, padding=1),
            nn.Sigmoid()
        )

        # -------- Classifier --------
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(latent_size*base, num_classes)
        )

    def encode(self, x):
        x = self.encoder(x)
        return self.encoder_mu(x), self.encoder_logvar(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        class_logits = self.classifier(z)
        return recon, mu, logvar, class_logits


    # Loss function: recon loss + KL divergence + optional SSIM
    # 损失函数：重建误差 + KL散度 + （可选）结构相似性SSIM
    def loss_function(self, recon_x, x, mu, logvar, class_logits, labels, epoch, params):
        # ===== 原来的 VAE loss =====
        annealing = params['annealing']
        beta = params['beta']
        alpha_scalar = params['alpha']
        batch_size = x.shape[0]
        scale_factor = 1 / (batch_size * self.base)

        def linear_annealing(init, fin, step, annealing_steps):
            if annealing_steps == 0: return fin
            delta = fin - init
            return min(init + delta * step / annealing_steps, fin)

        C = linear_annealing(0,1,epoch,100) if annealing==1 else 0

        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) * scale_factor
        l1_loss = nn.L1Loss(reduction='sum')
        recon_loss = l1_loss(recon_x, x) * scale_factor
        ssim_loss = 1 - ssim(x, recon_x, data_range=1, nonnegative_ssim=True)
        recon_mix = alpha_scalar * recon_loss + (1-alpha_scalar) * ssim_loss * batch_size
        beta_norm = (beta * self.latent_size * self.base) / (64*64)
        vae_loss = recon_mix + beta_norm * (kld - C).abs()

        # ===== 分类损失 =====
        # labels: [B], class_logits: [B, num_classes]
        class_loss_fn = nn.CrossEntropyLoss()
        class_loss = class_loss_fn(class_logits, labels)

        # 可以用一个权重 lambda 调节分类损失比例
        lambda_class = params.get('lambda_class', 5.0)
        total_loss = vae_loss + lambda_class * class_loss

        # 返回额外信息
        ssim_score = ssim(x, recon_x, data_range=1, nonnegative_ssim=True)
        return total_loss, recon_loss, kld, ssim_score, vae_loss, class_loss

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