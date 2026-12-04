"""세 스크립트가 공유하는 설정 (torch 없이도 import 가능).

수집/학습/추론에서 클래스 정의와 ROI 처리 방식이 어긋나지 않도록 한 곳에 모았다.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
SOUND_DIR = ROOT / "sounds"

CLASS_NAMES = ["Fist", "One", "Two", "Three", "Four", "Five"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

# ImageNet 정규화 값 (두 모델에 동일하게 적용)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def roi_box(frame_shape, ratio: float = 0.55, side: str = "right"):
    """프레임 크기에 비례한 정사각형 ROI 좌표 (x1, y1, x2, y2)를 계산한다."""
    h, w = frame_shape[:2]
    size = max(32, int(min(h, w) * min(max(ratio, 0.1), 0.95)))
    margin = int(w * 0.05)
    if side == "left":
        x1 = margin
    elif side == "center":
        x1 = (w - size) // 2
    else:
        x1 = w - size - margin
    x1 = min(max(x1, 0), w - size)
    y1 = (h - size) // 2
    return x1, y1, x1 + size, y1 + size


def add_roi_args(parser):
    """수집과 추론에서 같은 ROI 옵션을 쓰도록 공통 인자를 등록한다."""
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호")
    parser.add_argument("--roi-side", choices=["left", "center", "right"], default="right")
    parser.add_argument("--roi-ratio", type=float, default=0.55, help="프레임 짧은 변 대비 ROI 크기")


def open_camera(index: int):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"웹캠 {index}번을 열 수 없습니다. --camera 값과 카메라 권한을 확인하세요.")
    return cap


def put_text(img, text, org, color=(255, 255, 255), scale=0.6, thickness=1):
    """검은 그림자가 있는 텍스트 (cv2는 한글을 그릴 수 없어 화면 문구는 영어)."""
    # OpenCV 버전에 따라 두께가 글자 폭을 바꾸므로, 같은 두께로 위치만 옮겨 그림자를 만든다
    shadow = (org[0] + 2, org[1] + 2)
    cv2.putText(img, text, shadow, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def save_image(path: Path, image) -> bool:
    """한글 경로(Windows)에서도 저장되도록 imencode + tofile 사용."""
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def list_images(class_dir: Path):
    if not class_dir.is_dir():
        return []
    return sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def session_of(path: Path) -> str:
    """파일명 's<세션ID>_...'에서 촬영 세션을 추출한다. 형식이 다르면 파일 하나를 한 세션으로 본다."""
    head = path.stem.split("_")[0]
    return head if head.startswith("s") and head[1:].isdigit() else path.stem


def split_dataset(data_dir: Path, mode: str = "random", seed: int = 42):
    """Train 70 / Val 15 / Test 15 분할. {"train": [(경로, 라벨)], "val": [...], "test": [...]}

    - random : 이미지 단위 계층적(stratified) 분할
    - session: 촬영 세션 단위 분할. 연속 촬영한 거의 같은 프레임이 Train과 Test에
               나뉘어 들어가는 누수를 막는다. 클래스별 세션이 3개 이상 필요하다.
               세션 단위로 나누므로 이미지 비율은 70/15/15에서 벗어날 수 있다.
    """
    splits = {"train": [], "val": [], "test": []}
    per_class = []
    for label in range(NUM_CLASSES):
        files = list_images(data_dir / str(label))
        if len(files) < 10:
            raise SystemExit(f"{data_dir / str(label)}: 이미지가 {len(files)}장입니다. 클래스당 최소 10장(권장 300장 이상)이 필요합니다.")
        per_class.append(files)

    if mode == "random":
        from sklearn.model_selection import train_test_split

        items = [(str(p), label) for label, files in enumerate(per_class) for p in files]
        labels = [y for _, y in items]
        train, rest = train_test_split(items, test_size=0.30, stratify=labels, random_state=seed)
        val, test = train_test_split(rest, test_size=0.50, stratify=[y for _, y in rest], random_state=seed)
        splits.update(train=train, val=val, test=test)
    else:
        rng = random.Random(seed)
        for label, files in enumerate(per_class):
            groups = {}
            for p in files:
                groups.setdefault(session_of(p), []).append((str(p), label))
            keys = sorted(groups)
            if len(keys) < 3:
                raise SystemExit(f"클래스 {label}: 세션이 {len(keys)}개입니다. session 분할에는 3개 이상 필요합니다.")
            rng.shuffle(keys)
            n_hold = max(1, round(len(keys) * 0.15))
            for i, key in enumerate(keys):
                name = "test" if i < n_hold else "val" if i < 2 * n_hold else "train"
                splits[name].extend(groups[key])
    return splits


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
