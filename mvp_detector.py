import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNReLU(3, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(
            ConvBNReLU(64, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage3 = nn.Sequential(
            ConvBNReLU(128, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage4 = nn.Sequential(
            ConvBNReLU(256, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage5 = nn.Sequential(
            ConvBNReLU(256, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return x


class ContextAttentionBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)

        self.path1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.path2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.SiLU(inplace=True),
        )
        self.expand = nn.Conv2d(reduced_channels, channels * 2, kernel_size=1, bias=True)

        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x):
        u1 = self.path1(x)
        u2 = self.path2(x)
        u = u1 + u2

        s = self.gap(u)
        z = self.expand(self.reduce(s))
        z = z.view(z.size(0), 2, -1, 1, 1)
        weights = F.softmax(z, dim=1)
        a = weights[:, 0, :, :, :]
        b = weights[:, 1, :, :, :]

        v = (a * u1) + (b * u2)

        avg_pool = torch.mean(v, dim=1, keepdim=True)
        max_pool = torch.amax(v, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_pool, max_pool], dim=1)
        m_s = torch.sigmoid(self.spatial(spatial_input))

        y = v * m_s
        return y + x


class DecoupledHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.bbox_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 4, kernel_size=1, bias=True),
        )
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, kernel_size=1, bias=True),
        )
        self.obj_head = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

    def forward(self, x):
        bbox = self.bbox_head(x)
        cls = self.cls_head(x)
        obj = self.obj_head(x)
        return bbox, cls, obj


class MVP_Detector(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = Backbone()
        self.cab = ContextAttentionBlock(channels=256, reduction=16)
        self.head = DecoupledHead(in_channels=256, num_classes=num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        cab_out = self.cab(feats)
        bbox, cls, obj = self.head(cab_out)
        return bbox, cls, obj


if __name__ == "__main__":
    model = MVP_Detector(num_classes=80)
    x = torch.randn(2, 3, 640, 640)
    bbox_out, cls_out, obj_out = model(x)
    print("Bbox output shape:", tuple(bbox_out.shape))
    print("Cls output shape:", tuple(cls_out.shape))
    print("Obj output shape:", tuple(obj_out.shape))
