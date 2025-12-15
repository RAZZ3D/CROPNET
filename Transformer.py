import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLPBlock(dim, mlp_ratio, dropout)

    def forward(self, x):
        # x: [B, N, D]
        attn_input = self.norm1(x)
        attn_out, _ = self.attn(attn_input, attn_input, attn_input)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TubePatchEmbed(nn.Module):
    """
    Spatio-temporal patch embedding.
    Input:  [B, T, C, H, W]
    Output: [B, N_patches, D]
    """
    def __init__(self, in_channels, tube_size, img_size, d_model):
        super().__init__()
        self.T, self.P, self.Q = tube_size  # T, patch_h, patch_w
        T_in, H, W = img_size

        assert T_in == self.T, "For now, tube T must match input T (can relax later)."
        assert H % self.P == 0 and W % self.Q == 0, "H, W must be divisible by patch size."

        self.num_patches_h = H // self.P
        self.num_patches_w = W // self.Q
        self.num_patches = self.num_patches_h * self.num_patches_w

        self.proj = nn.Linear(self.T * in_channels * self.P * self.Q, d_model)

    def forward(self, x):
        B, T, C, H, W = x.shape
        # [B, T, C, H, W] → [B, T, H, W, C]
        x = x.permute(0, 1, 3, 4, 2).contiguous()

        # split into patches
        x = x.view(
            B,
            T,
            self.num_patches_h, self.P,
            self.num_patches_w, self.Q,
            -1  # C
        )
        # [B, T, Hp, P, Wp, Q, C] → [B, Hp*Wp, T*P*Q*C]
        x = x.permute(0, 2, 4, 1, 3, 5, 6).contiguous()
        x = x.reshape(B, self.num_patches, -1)

        x = self.proj(x)  # [B, N_patches, D]
        return x

class TemporalEncoderSCTF(nn.Module):
    def __init__(self, d_model=256, depth=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, x, cls_token):
        """
        x:        [B, N, D]    (patch tokens)
        cls_token:[B, 1, D]
        """
        # prepend cls
        x = torch.cat([cls_token, x], dim=1)  # [B, 1+N, D]
        for blk in self.blocks:
            x = blk(x)
        cls_out = x[:, :1, :]      # [B, 1, D]
        patch_tokens = x[:, 1:, :] # [B, N, D]
        return patch_tokens, cls_out


class SpatialEncoder(nn.Module):
    def __init__(self, d_model=256, depth=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, patch_tokens, cls_token):
        """
        patch_tokens: [B, N, D]
        cls_token   : [B, 1, D]
        """
        x = torch.cat([cls_token, patch_tokens], dim=1)  # [B, 1+N, D]
        for blk in self.blocks:
            x = blk(x)
        cls_out = x[:, 0, :]  # [B, D]
        return cls_out

class Razz3D_TSViT_SCTF(nn.Module):
    def __init__(self,
                 num_classes=18,
                 img_size=(12, 128, 128),     # (T,H,W)
                 s2_channels=10,
                 s1_channels=2,
                 tube_size=(12, 4, 4),
                 d_model=256,
                 depth_temporal=4,
                 depth_spatial=4,
                 num_heads=4,
                 dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.img_size = img_size
        self.H, self.W = img_size[1], img_size[2]

        # --- embeddings (same as before) ---
        self.s2_embed = TubePatchEmbed(s2_channels, tube_size, img_size, d_model)
        self.s1_embed = TubePatchEmbed(s1_channels, tube_size, img_size, d_model)

        self.num_patches_h = self.s2_embed.num_patches_h
        self.num_patches_w = self.s2_embed.num_patches_w
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.patch_size = (tube_size[1], tube_size[2])

        self.pos_embed_s2 = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.pos_embed_s1 = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.cls_s2 = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_s1 = nn.Parameter(torch.zeros(1, 1, d_model))

        self.temporal_s2 = TemporalEncoderSCTF(d_model, depth_temporal, num_heads, dropout)
        self.temporal_s1 = TemporalEncoderSCTF(d_model, depth_temporal, num_heads, dropout)
        self.spatial = SpatialEncoder(d_model, depth_spatial, num_heads, dropout)

        # --- decoder for pixel map reconstruction ---
        self.decoder = nn.Sequential(
            nn.Conv2d(d_model, d_model // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, d_model // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 4, num_classes, 1)
        )

        self.norm = nn.LayerNorm(d_model)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed_s2, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_s1, std=0.02)
        nn.init.trunc_normal_(self.cls_s2, std=0.02)
        nn.init.trunc_normal_(self.cls_s1, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x_s2, x_s1):
        """
        Input:
          x_s2: [B,T,Cs2,H,W]
          x_s1: [B,T,Cs1,H,W]
        Output:
          logits: [B,num_classes,H,W]
        """
        B = x_s2.shape[0]
        s2_tokens = self.s2_embed(x_s2) + self.pos_embed_s2
        s1_tokens = self.s1_embed(x_s1) + self.pos_embed_s1
        cls_s2 = self.cls_s2.expand(B, -1, -1)
        cls_s1 = self.cls_s1.expand(B, -1, -1)

        s2_tokens, cls_s2_out = self.temporal_s2(s2_tokens, cls_s2)
        s1_tokens, cls_s1_out = self.temporal_s1(s1_tokens, cls_s1)

        patch_tokens = 0.5 * (s2_tokens + s1_tokens)
        patch_tokens = self.norm(patch_tokens)

        # reshape back to spatial grid
        feat_map = patch_tokens.transpose(1, 2).reshape(
            B, self.d_model, self.num_patches_h, self.num_patches_w
        )

        # upsample patches back to full resolution
        feat_map = F.interpolate(
            feat_map,
            size=(self.H, self.W),
            mode="bilinear",
            align_corners=False,
        )

        logits = self.decoder(feat_map)  # [B,num_classes,H,W]
        return logits

