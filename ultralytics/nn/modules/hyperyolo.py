import time
import pdb
import torch
import torch.nn as nn
from .conv import GroupConv,FDConv,Conv
from .block import  Bottleneck_FDConv,Bottleneck

__all__ = ( 'MFNet', 'HGFD')

class MFNet(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, p=1, kernel_size=3, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv_first = Conv(c1, 2 * self.c, 1, 1)
        self.cv_final = Conv((4 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_FDConv(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

        self.cv_block_1 = Conv(2 * self.c, self.c, 1, 1)
        dim_hid = int(p * 2 * self.c)
        self.cv_block_2 = nn.Sequential(Conv(2 * self.c, dim_hid, 1, 1), GroupConv(dim_hid, dim_hid, kernel_size, 1),
                                        Conv(dim_hid, self.c, 1, 1))
    def forward(self, x):
        y = self.cv_first(x)
        y0 = self.cv_block_1(y)
        y1 = self.cv_block_2(y)
        y2, y3 = y.chunk(2, 1)
        y = list((y0, y1, y2, y3))
        y.extend(m(y[-1]) for m in self.m)

        return self.cv_final(torch.cat(y, 1))


class HGFD(nn.Module):

    def __init__(self, c1, c2, threshold):
        super().__init__()
        self.threshold = threshold

        self.fdconv = FDConv(c1, c2, kernel_size=1)

        self.freq_scaler = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, max(c1 // 8, 4), 1),
            nn.ReLU(),
            nn.Conv2d(max(c1 // 8, 4), 1, 1),
            nn.Sigmoid()
        )

        self.attn = nn.Sequential(
            nn.Linear(c1, max(c1 // 4, 4)),
            nn.ReLU(),
            nn.Linear(max(c1 // 4, 4), 1),
            nn.Sigmoid()
        )

        self.v2e = MessageAgg(agg_method="attn")
        self.e2v = MessageAgg(agg_method="mean")

        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):

        freq_scale = self.freq_scaler(x).view(x.size(0), 1, 1)
        dynamic_threshold = self.threshold * (1.0 + freq_scale)


        x_proj = self.fdconv(x)  # [B, C, H, W]


        b, c, h, w = x_proj.shape
        x_flat = x_proj.view(b, c, -1).transpose(1, 2)  # [B, H*W, C]


        if x_flat.dtype == torch.float16:

            with torch.cuda.amp.autocast(enabled=False):
                distance = torch.cdist(x_flat.float(), x_flat.float())
        else:
            distance = torch.cdist(x_flat, x_flat)

        hg = distance < dynamic_threshold.to(distance.dtype)
        hg = hg.to(x_flat.dtype)


        attn_weights = self.attn(x_flat).squeeze(-1)  # [B, H*W]


        E = self.v2e(x_flat, hg.transpose(1, 2), attn_weights)


        x_out = self.e2v(E, hg) + x_flat  # 残差连接


        x_out = x_out.transpose(1, 2).contiguous().view(b, c, h, w)
        return self.act(self.bn(x_out))





class MessageAgg(nn.Module):
    def __init__(self, agg_method="attn"):
        super().__init__()
        self.agg_method = agg_method

    def forward(self, X, path, attn_weights=None):
        # 确保所有输入在同一数据类型
        if X.dtype != path.dtype:
            path = path.to(X.dtype)

        if attn_weights is not None and attn_weights.dtype != X.dtype:
            attn_weights = attn_weights.to(X.dtype)

        if self.agg_method == "attn" and attn_weights is not None:
            if X.dtype == torch.float16:
                with torch.cuda.amp.autocast(enabled=False):
                    X_weighted = X.float() * attn_weights.float().unsqueeze(-1)
                    agg = torch.matmul(path.float(), X_weighted)
                    norm = torch.matmul(path.float(), attn_weights.float().unsqueeze(-1)) + 1e-6
                    agg = (agg / norm).to(X.dtype)
            else:
                X_weighted = X * attn_weights.unsqueeze(-1)
                agg = torch.matmul(path, X_weighted)
                norm = torch.matmul(path, attn_weights.unsqueeze(-1)) + 1e-6
                agg = agg / norm
            return agg

        elif self.agg_method == "mean":
            if X.dtype == torch.float16:
                with torch.cuda.amp.autocast(enabled=False):
                    agg = torch.matmul(path.float(), X.float())
                    norm = 1 / (torch.sum(path.float(), dim=2, keepdim=True) + 1e-6)
                    agg = (norm * agg).to(X.dtype)
            else:
                agg = torch.matmul(path, X)
                norm = 1 / (torch.sum(path, dim=2, keepdim=True) + 1e-6)
                agg = norm * agg
            return agg

        elif self.agg_method == "sum":
            if X.dtype == torch.float16:
                with torch.cuda.amp.autocast(enabled=False):
                    agg = torch.matmul(path.float(), X.float()).to(X.dtype)
            else:
                agg = torch.matmul(path, X)
            return agg

        return X

