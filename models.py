import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

class MDW(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(MDW, self).__init__()
        self.dw3 = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch)
        self.dw5 = nn.Conv2d(in_ch, in_ch, 5, stride=2, padding=2, groups=in_ch)
        self.dw7 = nn.Conv2d(in_ch, in_ch, 7, stride=2, padding=3, groups=in_ch)
        self.pw = nn.Conv2d(in_ch * 3, out_ch, 1)

    def forward(self, x):
        x3 = self.dw3(x)
        x5 = self.dw5(x)
        x7 = self.dw7(x)
        x = torch.cat([x3, x5, x7], dim=1)
        x = self.pw(x)
        return x

class FC(nn.Module):
    def __init__(self, in_ch1, in_ch2, out_ch):
        super(FC, self).__init__()
        self.conv = nn.Conv2d(in_ch1 + in_ch2, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        x = F.relu(self.bn(self.conv(x)))
        return x

class MCSA(nn.Module):
    def __init__(self, channels_list):
        super(MCSA, self).__init__()
        self.num_layers = len(channels_list)
        self.fc_layers = nn.ModuleList([nn.Linear(c, c) for c in channels_list])
        self.softmax = nn.Softmax(dim=1)
    def forward(self, features):
        batch_size = features[0].shape[0]
        min_H = min([f.size(2) for f in features])
        min_W = min([f.size(3) for f in features])
        resized_feats = [F.adaptive_avg_pool2d(f, (min_H, min_W)) for f in features]
        pooled = [F.adaptive_avg_pool2d(f, 1).view(batch_size, f.shape[1]) for f in resized_feats]
        attn_scores = torch.stack([fc(pooled[i]) for i, fc in enumerate(self.fc_layers)], dim=1)
        attn_weights = self.softmax(attn_scores.mean(dim=2))
        fused = 0
        for i in range(self.num_layers):
            w = attn_weights[:, i].view(-1, 1, 1, 1)
            fused += resized_feats[i] * w
        return fused

class FDA(nn.Module):
    def __init__(self, channels):
        super(FDA, self).__init__()
        self.dil3 = nn.Conv2d(channels, channels, 3, padding=3, dilation=3)
        self.dil5 = nn.Conv2d(channels, channels, 3, padding=5, dilation=5)
        self.dil7 = nn.Conv2d(channels, channels, 3, padding=7, dilation=7)
        self.conv1x1 = nn.Conv2d(channels * 3, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
    def forward(self, x):
        x3 = F.relu(self.dil3(x))
        x5 = F.relu(self.dil5(x))
        x7 = F.relu(self.dil7(x))
        x = torch.cat([x3, x5, x7], dim=1)
        x = F.relu(self.bn(self.conv1x1(x)))
        return x

class RGNet50(nn.Module):
    def __init__(self, num_classes=10, num_channels=1, pretrained=True):
        super(RGNet50, self).__init__()
        resnet = resnet50(pretrained=pretrained)
        if num_channels != 3:
            resnet.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 用resnet layer1-layer4替代四层DoubleC
        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )  # 输出64通道

        self.layer1 = resnet.layer1  # 256通道
        self.layer2 = resnet.layer2  # 512通道
        self.layer3 = resnet.layer3  # 1024通道
        self.layer4 = resnet.layer4  # 2048通道

        self.mdw0 = MDW(num_channels, 64)    
        self.mdw1 = MDW(64, 256)             
        self.mdw2 = MDW(256, 512)             
        self.mdw3 = MDW(512, 1024)            
        self.mdw4 = MDW(1024, 2048)           

        # FC模块，统一输出256通道
        self.fc1 = FC(256, 256, 256)
        self.fc2 = FC(512, 512, 256)
        self.fc3 = FC(1024, 1024, 256)
        self.fc4 = FC(2048, 2048, 256)

        # MCSA融合4层特征
        self.mcsa = MCSA([256]*4)

        # 四层FDA和1x1卷积模块
        self.fda_blocks = nn.ModuleList([FDA(256) for _ in range(4)])
        self.conv1x1_blocks = nn.ModuleList([nn.Conv2d(256, 256, 1) for _ in range(4)])

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # 最终分类卷积
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        x0 = x
        x1 = self.layer0(x0)  # 64通道
        l1 = self.layer1(x1)  # 256通道
        l2 = self.layer2(l1)  # 512通道
        l3 = self.layer3(l2)  # 1024通道
        l4 = self.layer4(l3)  # 2048通道

        # MDW处理
        m0 = self.mdw0(x)
        m1 = self.mdw1(m0)
        m2 = self.mdw2(m1)
        m3 = self.mdw3(m2)
        m4 = self.mdw4(m3)

        # FC融合（concat + conv）
        f1 = self.fc1(l1, m1)  # 256
        f2 = self.fc2(l2, m2)  # 256
        f3 = self.fc3(l3, m3)  # 256
        f4 = self.fc4(l4, m4)  # 256

        # Step 1: 统一 MCSA 特征（只做一次）
        mcsa_out = self.mcsa([f1, f2, f3, f4])

        # Step 2: 从 f4 开始逐步上采样解码
        up = f4
        for i in range(4):
            # Conv 处理当前上一步特征
            conv_out = self.conv1x1_blocks[i](up)

            # MCSA 融合（直接调整空间尺寸）
            mcsa_resized = F.interpolate(mcsa_out, size=conv_out.shape[2:], mode='bilinear', align_corners=False)
            
            # 合并特征 + FDA
            merged = conv_out + mcsa_resized
            up = self.fda_blocks[i](merged)


        # 最终分类 + 池化
        out = self.classifier(up)
        out = F.adaptive_avg_pool2d(out, 1).squeeze(-1).squeeze(-1)
        return out