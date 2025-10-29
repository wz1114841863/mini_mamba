import torch
import torch.nn as nn

from vim import VMamba, MambaConfig
from timm.models.layers import PatchEmbed


class VisionMambaLM(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        embed_dim=768,
        depth=12,
        **mamba_kwargs
    ):
        super().__init__()

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        config = MambaConfig(
            d_model=embed_dim, n_layers=depth, bidirectional=True, **mamba_kwargs
        )
        self.mamba = VMamba(config)

        self.norm_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.patch_embed(x)  # (B, L, D)
        x = x + self.pos_embed
        x = self.mamba(x)  # (B, L, D)
        x = self.norm_f(x.mean(1))  # 全局池化
        return self.head(x)  # (B, num_classes)

    # 常数缓存推理(可选)
    def step(self, x, caches):
        # x: (B, 1, D)  逐 patch 或逐 token
        x, caches = self.mamba.step(x, caches)
        return x, caches
