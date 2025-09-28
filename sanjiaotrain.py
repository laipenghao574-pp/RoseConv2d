# sanjiaotrain.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sanjiao import TriangleConv2d  # 确保 sanjiao.py 中定义了 TriangleConv2d
from PIL import Image
import numpy as np
from sklearn.metrics import precision_score, accuracy_score, average_precision_score
from torch.nn import functional as F
from tqdm import tqdm
from torchsummary import summary
from torchvision.ops import box_iou
from torch import amp


# 自定义数据集
class FireDetectionDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.image_files = sorted(os.listdir(images_dir))
        self.label_files = sorted(os.listdir(labels_dir))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        label_path = os.path.join(self.labels_dir, self.label_files[idx])

        image = Image.open(img_path).convert("RGB")
        boxes = []
        labels = []
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                labels.append(int(parts[0]))
                if len(parts) < 5:
                    raise ValueError(f"标签文件 {label_path} 中的行格式错误: {line}")
                x_center, y_center, width, height = map(float, parts[1:5])
                img_width, img_height = image.size
                x1 = (x_center - width / 2) * img_width
                y1 = (y_center - height / 2) * img_height
                x2 = (x_center + width / 2) * img_width
                y2 = (y_center + height / 2) * img_height
                boxes.append([x1, y1, x2, y2])

        if not boxes:
            # 如果没有目标，添加一个默认的目标
            boxes = [[0, 0, 0, 0]]
            labels = [0]  # 非火类别

        # 只选择第一个目标
        box = boxes[0]
        label = labels[0]

        if self.transform:
            image = self.transform(image)

        target = {}
        target['boxes'] = torch.tensor([box], dtype=torch.float32)  # 保持维度为 [1, 4]
        target['labels'] = torch.tensor([label], dtype=torch.int64)  # 保持维度为 [1]

        return image, target


# ECA模块
class ECALayer(nn.Module):
    def __init__(self, channel, k_size=3):
        super(ECALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


# CBAM模块
class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=16, kernel_size=7):
        super(CBAMLayer, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel Attention
        x_out = self.channel_attention(x) * x

        # Spatial Attention
        max_out, _ = torch.max(x_out, dim=1, keepdim=True)
        avg_out = torch.mean(x_out, dim=1, keepdim=True)
        x_out = torch.cat([max_out, avg_out], dim=1)
        spatial_attention = self.spatial_attention(x_out)

        # 应用空间注意力
        x_out = spatial_attention * x

        return x_out


# 定义目标检测模型
class FireDetectionModel(nn.Module):
    def __init__(self, num_classes=2):
        super(FireDetectionModel, self).__init__()
        self.conv1 = TriangleConv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.LeakyReLU(negative_slope=0.01)
        self.eca1 = ECALayer(32)

        self.conv2 = TriangleConv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.adjust1 = nn.Conv2d(32, 64, kernel_size=1)
        self.cbam1 = CBAMLayer(64)

        self.fc1 = nn.Linear(64 * 4 * 4, 128)  # 假设输入图片大小为64x64
        self.fc_classes = nn.Linear(128, num_classes)
        self.fc_boxes = nn.Linear(128, 4)  # 输出边界框坐标

    def forward(self, x):
        # 第一层卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.eca1(x)

        # 第二层卷积 + 残差连接
        residual = self.adjust1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.cbam1(x)
        x += residual

        x = nn.functional.adaptive_avg_pool2d(x, (4, 4))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)

        class_scores = self.fc_classes(x)  # 计算类别分数
        box_coords = self.fc_boxes(x)  # 边界框坐标

        # 将预测的边界框坐标转换为绝对坐标
        img_size = 256  # 假设输入图片大小为64x64
        box_coords = torch.sigmoid(box_coords) * img_size

        # 返回预测和标签
        return {
            'pred_boxes': box_coords,  # 预测的边界框
            'scores': class_scores,
        }


# 评估函数
def iou_loss(pred_boxes, target_boxes):
    # 计算 IoU
    iou = box_iou(pred_boxes, target_boxes)
    # 计算 IoU 损失
    loss = 1 - iou.diag().mean()
    return loss

# 计算 mAP@50-95
def calculate_map(pred_boxes, pred_scores, target_boxes, target_labels, iou_thresholds=np.arange(0.5, 1.0, 0.05)):
    # 将所有预测和目标标签展平为 1D 数组
    pred_scores = torch.cat(pred_scores).numpy()
    target_labels = torch.cat(target_labels).numpy()

    # 选择正类的分数（假设正类是第二个类别）
    pred_scores = pred_scores[:, 1]

    aps = []
    for iou_threshold in iou_thresholds:
        # 计算每个 IoU 阈值下的 AP
        ap = average_precision_score(target_labels, pred_scores, average='macro')
        aps.append(ap)
    return np.mean(aps)

# 在训练循环中使用 IoU 损失和计算 mAP
def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for images, targets in tqdm(dataloader):
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        optimizer.zero_grad()
        outputs = model(images)

        # 确保 pred_boxes 和 targets['boxes'] 的形状为 [batch_size, 4]
        pred_boxes = outputs['pred_boxes']
        target_boxes = targets['boxes'].view(-1, 4)  # 确保形状正确

        loss = iou_loss(pred_boxes, target_boxes)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    all_pred_boxes = []
    all_pred_scores = []
    all_target_boxes = []
    all_target_labels = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}

            outputs = model(images)

            # 使用预测的边界框
            all_pred_boxes.append(outputs['pred_boxes'].cpu())
            all_pred_scores.append(outputs['scores'].cpu())
            all_target_boxes.append(targets['boxes'].cpu())
            all_target_labels.append(targets['labels'].cpu())

    # 计算 mAP@50-95
    map_score = calculate_map(all_pred_boxes, all_pred_scores, all_target_boxes, all_target_labels)
    return map_score

def main():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化数据集和数据加载器
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    # train_dataset = FireDetectionDataset(images_dir='E:/Fire-Detection/train/images', labels_dir='E:/Fire-Detection/train/labels', transform=transform)
    # train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    #
    # val_dataset = FireDetectionDataset(images_dir='E:/Fire-Detection/test/images', labels_dir='E:/Fire-Detection/test/labels', transform=transform)
    # val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4)


    train_dataset = FireDetectionDataset(images_dir=r'D:\yolov8com\ultralytics-main\datasets/train/images', labels_dir=r'D:\yolov8com\ultralytics-main\datasets/train/labels', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)

    val_dataset = FireDetectionDataset(images_dir=r'D:\yolov8com\ultralytics-main\datasets/test/images', labels_dir=r'D:\yolov8com\ultralytics-main\datasets/test/labels', transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4)

    # 初始化模型
    model = FireDetectionModel(num_classes=2).to(device)

    # 初始化优化器
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 训练和评估
    num_epochs = 10
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")

        # 训练一个 epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        # 评估模型
        map_score = evaluate(model, val_loader, device)
        print(f"Validation mAP@50-95: {map_score:.4f}")

if __name__ == "__main__":
    main()