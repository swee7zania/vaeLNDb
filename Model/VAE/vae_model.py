# vae_model_GCBlock.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim

# ===== 改进版 Global Context Block (GCBlock) =====
class GCBlock(nn.Module):
    def __init__(self, in_channels, ratio=16, init_alpha=0.5):
        """
        in_channels: 输入通道数
        ratio: 通道压缩比
        init_alpha: 残差增强初始比例，可学习
        """
        super(GCBlock, self).__init__()
        self.in_channels = in_channels
        self.ratio = ratio
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # 通道注意力
        self.conv_mask = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.softmax = nn.Softmax(dim=2)

        # 通道变换
        self.channel_transform = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // ratio, kernel_size=1),
            nn.LayerNorm([in_channels // ratio, 1, 1]),
            nn.GELU(),  # GELU 替代 ReLU
            nn.Conv2d(in_channels // ratio, in_channels, kernel_size=1)
        )

        # 可学习残差增强比例
        self.alpha = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))

    def forward(self, x):
        b, c, h, w = x.size()
        # ===== context modeling =====
        input_x = x.view(b, c, -1)  # [B, C, H*W]
        context_mask = self.conv_mask(x).view(b, 1, -1)  # [B, 1, H*W]
        context_mask = self.softmax(context_mask)        # softmax across H*W
        context = torch.bmm(input_x, context_mask.permute(0, 2, 1))  # [B, C, 1]
        context = context.view(b, c, 1, 1)

        # ===== transform =====
        transform = self.channel_transform(context)
        out = x + self.alpha * transform  # 残差增强
        return out


# ===== VAE 中改进的引入方式示例 =====
# 思路：
# 1. 浅层 GCBlock 可以 init_alpha 小（0.2），深层 GCBlock alpha 较大（0.5-1.0）
# 2. 仅在重要卷积层后加入 GCBlock，避免浅层过多干扰纹理

class VAE(nn.Module):
    def __init__(self, base, latent_size, num_classes=2):
        super(VAE, self).__init__()
        self.base = base
        self.latent_size = latent_size
        self.num_classes = num_classes

        # 编码器
        self.encoder = nn.Sequential(
            Conv(1, base, 3, stride=1, padding=1),
            # 浅层 GCBlock，alpha 小
            GCBlock(base, ratio=16, init_alpha=0.2),

            Conv(base, 2*base, 3, stride=1, padding=1),
            GCBlock(2*base, ratio=16, init_alpha=0.3),

            Conv(2*base, 2*base, 3, stride=2, padding=1),
            Conv(2*base, 2*base, 3, stride=1, padding=1),
            GCBlock(2*base, ratio=16, init_alpha=0.5),

            Conv(2*base, 4*base, 3, stride=2, padding=1),
            Conv(4*base, 4*base, 3, stride=1, padding=1),
            GCBlock(4*base, ratio=16, init_alpha=0.7),

            Conv(4*base, 4*base, 3, stride=2, padding=1),
            nn.Conv2d(4*base, 32*base, 8),
            nn.GELU()
        )

        # 均值与方差
        self.encoder_mu = nn.Conv2d(32*base, latent_size*base, 1)
        self.encoder_logvar = nn.Conv2d(32*base, latent_size*base, 1)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_size*base, 32*base, 1),
            ConvTranspose(32*base, 4*base, 8),
            Conv(4*base, 4*base, 3, padding=1),
            GCBlock(4*base, ratio=16, init_alpha=0.5),
            ConvUpsampling(4*base, 4*base, 4, stride=2, padding=1),
            Conv(4*base, 2*base, 3, padding=1),
            GCBlock(2*base, ratio=16, init_alpha=0.3),
            ConvUpsampling(2*base, 2*base, 4, stride=2, padding=1),
            Conv(2*base, base, 3, padding=1),
            ConvUpsampling(base, base, 4, stride=2, padding=1),
            nn.Conv2d(base, 1, 3, padding=1),
            nn.Sigmoid()
        )

        # 分类头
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
        return mu + eps*std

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