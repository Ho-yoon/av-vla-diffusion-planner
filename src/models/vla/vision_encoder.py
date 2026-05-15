"""Vision encoder: multi-view cameras → BEV feature map."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class IPMProjector(nn.Module):
    """Inverse Perspective Mapping: single front-cam → BEV (simplified)."""

    def __init__(self, bev_h: int = 200, bev_w: int = 200, resolution: float = 0.5):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.resolution = resolution  # meters per pixel

    def forward(self, feat: torch.Tensor, intrinsic: torch.Tensor,
                extrinsic: torch.Tensor) -> torch.Tensor:
        """
        feat:       (B, C, H, W) camera feature map
        intrinsic:  (B, 3, 3)
        extrinsic:  (B, 4, 4) cam-to-ego transform
        Returns:    (B, C, bev_h, bev_w)
        """
        B, C, H, W = feat.shape
        # Build BEV grid in ego frame
        xs = torch.linspace(-self.bev_w // 2, self.bev_w // 2, self.bev_w,
                            device=feat.device) * self.resolution
        ys = torch.linspace(0, self.bev_h, self.bev_h,
                            device=feat.device) * self.resolution
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
        pts_ego = torch.stack([
            grid_x.flatten(),
            grid_y.flatten(),
            torch.zeros_like(grid_x.flatten()),
            torch.ones_like(grid_x.flatten()),
        ], dim=0).unsqueeze(0).expand(B, -1, -1)  # (B, 4, N)

        # Project to camera image plane
        R_inv = extrinsic[:, :3, :3].transpose(-1, -2)
        t = extrinsic[:, :3, 3:4]
        pts_cam = R_inv @ pts_ego[:, :3] - R_inv @ t  # (B, 3, N)

        valid = pts_cam[:, 2] > 0.1
        pts_img = intrinsic @ pts_cam  # (B, 3, N)
        u = pts_img[:, 0] / (pts_img[:, 2] + 1e-6)
        v = pts_img[:, 1] / (pts_img[:, 2] + 1e-6)

        # Normalize to [-1, 1] for grid_sample
        u_norm = 2.0 * u / W - 1.0
        v_norm = 2.0 * v / H - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).view(B, self.bev_h, self.bev_w, 2)

        bev = F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return bev


class VisionEncoder(nn.Module):
    """
    Multi-view camera → BEV feature map.
    Backbone: DINOv2-small (default) or any timm model.
    """

    def __init__(
        self,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        bev_h: int = 200,
        bev_w: int = 200,
        bev_channels: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w

        try:
            import timm
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, features_only=True
            )
            feat_channels = self.backbone.feature_info[-1]["num_chs"]
        except (ImportError, RuntimeError):
            # Fallback: simple CNN backbone
            self.backbone = self._simple_cnn()
            feat_channels = 256

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.neck = nn.Sequential(
            nn.Conv2d(feat_channels, bev_channels, 1),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(),
        )
        self.projector = IPMProjector(bev_h, bev_w)
        self.bev_channels = bev_channels

    def forward(
        self,
        images: torch.Tensor,          # (B, N_cams, 3, H, W)
        intrinsics: torch.Tensor,       # (B, N_cams, 3, 3)
        extrinsics: torch.Tensor,       # (B, N_cams, 4, 4)
    ) -> torch.Tensor:
        B, N, C, H, W = images.shape
        imgs_flat = images.view(B * N, C, H, W)

        # Extract features
        try:
            feats = self.backbone(imgs_flat)[-1]  # (BN, feat_ch, h, w)
        except TypeError:
            feats = self.backbone(imgs_flat)      # fallback CNN

        feats = self.neck(feats)                  # (BN, bev_ch, h, w)
        _, ch, fh, fw = feats.shape
        feats = feats.view(B, N, ch, fh, fw)

        # Project each camera to BEV and max-pool across cameras
        bev_list = []
        for i in range(N):
            bev_i = self.projector(feats[:, i], intrinsics[:, i], extrinsics[:, i])
            bev_list.append(bev_i)

        bev = torch.stack(bev_list, dim=1).max(dim=1).values  # (B, bev_ch, H_bev, W_bev)
        return bev

    @staticmethod
    def _simple_cnn() -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
        )
