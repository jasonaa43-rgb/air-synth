"""모델 정의, 전처리 파이프라인, 체크포인트 로드."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models, transforms

from common import CLASS_NAMES, MEAN, NUM_CLASSES, STD

MODEL_NAMES = ["custom_cnn", "mobilenet_v2"]


def build_transforms(img_size: int, train: bool, hflip: float = 0.5,
                     rotation: float = 12.0, brightness: float = 0.3, contrast: float = 0.3):
    """Train에만 증강을 적용하고 Val/Test/실시간 추론은 리사이즈 + 정규화만 한다."""
    steps = [transforms.Resize((img_size, img_size))]
    if train:
        steps += [
            # 손가락 개수는 좌우가 바뀌어도 같으므로 반전 가능 (왼손/오른손 대응)
            transforms.RandomHorizontalFlip(p=hflip),
            # 손목 각도 변화 대응
            transforms.RandomRotation(degrees=rotation),
            # 조명 변화 대응
            transforms.ColorJitter(brightness=brightness, contrast=contrast, saturation=0.2),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def conv_block(in_ch: int, out_ch: int, dropout: float):
    """Conv -> BatchNorm -> ReLU -> MaxPool -> Dropout (해상도를 절반으로 줄인다)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class CustomCNN(nn.Module):
    """직접 설계한 CNN. 224 입력 기준 224→112→56→28→14→7."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, 0.05),     # 에지, 색 경계
            conv_block(32, 64, 0.05),    # 윤곽 조각
            conv_block(64, 128, 0.10),   # 손가락 형태
            conv_block(128, 256, 0.10),  # 손가락 배치
            conv_block(256, 256, 0.10),  # 손 전체 구조
        )
        # 손가락의 대략적인 위치 정보를 남기기 위해 4x4로 풀링
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class MobileNetV2Transfer(nn.Module):
    """ImageNet 사전학습 MobileNetV2의 분류 헤드를 6클래스로 교체."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = False):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.net = models.mobilenet_v2(weights=weights)
        self.net.classifier[1] = nn.Linear(self.net.last_channel, num_classes)
        self.frozen_until = 0  # features[:frozen_until]이 동결 상태

    def freeze_features(self, unfreeze_last: int = 0):
        """뒤에서 unfreeze_last개 블록만 남기고 특징 추출부를 동결한다."""
        total = len(self.net.features)
        self.frozen_until = total - min(max(unfreeze_last, 0), total)
        for i, block in enumerate(self.net.features):
            for p in block.parameters():
                p.requires_grad = i >= self.frozen_until

    def train(self, mode: bool = True):
        super().train(mode)
        # 동결한 블록은 BatchNorm 통계도 갱신되지 않도록 eval 모드 유지
        for block in self.net.features[: self.frozen_until]:
            block.eval()
        return self

    def forward(self, x):
        return self.net(x)


def build_model(name: str, pretrained: bool = False):
    if name == "custom_cnn":
        return CustomCNN()
    if name == "mobilenet_v2":
        return MobileNetV2Transfer(pretrained=pretrained)
    raise ValueError(f"알 수 없는 모델: {name}")


def load_checkpoint(path, device):
    """체크포인트에서 모델과 설정을 복원한다."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if list(ckpt["class_names"]) != CLASS_NAMES:
        raise ValueError("체크포인트의 클래스 구성이 현재 설정과 다릅니다.")
    model = build_model(ckpt["model_name"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
