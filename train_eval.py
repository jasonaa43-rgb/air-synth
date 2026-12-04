"""CustomCNN과 MobileNetV2 전이학습을 같은 분할/프로토콜로 학습·비교한다."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import (CLASS_NAMES, DATASET_DIR, MEAN, NUM_CLASSES, OUTPUT_DIR, STD,
                    seed_everything, split_dataset)
from models import MODEL_NAMES, build_model, build_transforms, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="학습 및 평가")
    # ---- 실험에서 조절할 하이퍼파라미터 ----
    p.add_argument("--epochs", type=int, default=20, help="모델당 총 에폭")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="CustomCNN 및 MobileNetV2 헤드 학습률")
    p.add_argument("--finetune-lr", type=float, default=1e-4, help="MobileNetV2 미세조정 학습률")
    p.add_argument("--freeze-epochs", type=int, default=5, help="MobileNetV2 헤드만 학습하는 에폭")
    p.add_argument("--unfreeze-blocks", type=int, default=5, help="미세조정할 뒤쪽 블록 수 (0이면 계속 동결)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--hflip", type=float, default=0.5, help="좌우 반전 확률 (0이면 끔)")
    p.add_argument("--rotation", type=float, default=12.0)
    p.add_argument("--brightness", type=float, default=0.3)
    p.add_argument("--contrast", type=float, default=0.3)
    # ---- 실행 설정 ----
    p.add_argument("--seed", type=int, default=42, help="random_seed")
    p.add_argument("--split", choices=["random", "session"], default="random")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    p.add_argument("--data-dir", type=Path, default=DATASET_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true", help="사전학습 가중치 미사용 (동작 점검/비교 실험용)")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        p.error("--epochs는 1 이상, --batch-size는 2 이상이어야 합니다.")
    return args


def set_seed(seed: int):
    """난수 시드 고정. GPU 연산 일부는 완전히 동일하지 않을 수 있다."""
    seed_everything(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GestureDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def make_loader(items, transform, args, shuffle):
    generator = torch.Generator().manual_seed(args.seed)
    # BatchNorm은 크기 1 배치에서 학습할 수 없으므로 그런 마지막 배치만 버린다
    drop_last = shuffle and len(items) % args.batch_size == 1
    return DataLoader(GestureDataset(items, transform), batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, generator=generator, drop_last=drop_last)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """optimizer가 있으면 학습, 없으면 평가. (평균 loss, accuracy) 반환."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def make_optimizer(model, lr, args):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    return optimizer, scheduler


def train_model(name, loaders, args, device):
    set_seed(args.seed)  # 모델 실행 순서와 무관하게 같은 조건에서 시작
    transfer = name == "mobilenet_v2"
    pretrained = transfer and not args.no_pretrained
    model = build_model(name, pretrained=pretrained).to(device)
    if pretrained:
        model.freeze_features(0)  # 1단계: 특징 추출 (헤드만 학습)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = make_optimizer(model, args.lr, args)

    ckpt_path = args.output_dir / f"{name}_best.pt"
    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best = (-1.0, float("inf"))  # (val_acc, val_loss)
    best_epoch = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        # 2단계: 뒤쪽 블록을 풀고 낮은 학습률로 미세조정
        if pretrained and args.unfreeze_blocks > 0 and epoch == args.freeze_epochs + 1:
            model.freeze_features(args.unfreeze_blocks)
            optimizer, scheduler = make_optimizer(model, args.finetune_lr, args)
            print(f"  -> fine-tuning 시작 (뒤 {args.unfreeze_blocks}개 블록)")

        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(va_loss)
        for key, value in zip(history, [tr_loss, tr_acc, va_loss, va_acc]):
            history[key].append(value)
        print(f"[{name}] {epoch:02d}/{args.epochs} train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}")

        # Validation 정확도 우선, 동률이면 loss가 낮은 모델 저장
        if va_acc > best[0] or (va_acc == best[0] and va_loss < best[1]):
            best, best_epoch = (va_acc, va_loss), epoch
            torch.save({"model_name": name, "state_dict": model.state_dict(), "class_names": CLASS_NAMES,
                        "img_size": args.img_size, "mean": list(MEAN), "std": list(STD),
                        "epoch": epoch, "val_acc": va_acc, "val_loss": va_loss}, ckpt_path)

    info = {"best_epoch": best_epoch, "best_val_acc": best[0], "train_seconds": time.time() - started,
            "pretrained": pretrained, "checkpoint": ckpt_path.name}
    return ckpt_path, history, info


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def measure_latency(model, img_size, device, runs=100, warmup=10):
    """배치 크기 1의 순전파 평균 시간(ms). 이미지 읽기/전처리 시간은 제외."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync()
    return (time.perf_counter() - start) / runs * 1000


def plot_history(name, history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ["loss", "acc"], ["Loss", "Accuracy"]):
        ax.plot(epochs, history[f"train_{metric}"], marker="o", label="train")
        ax.plot(epochs, history[f"val_{metric}"], marker="s", label="val")
        ax.set(title=f"{name} - {title}", xlabel="Epoch", ylabel=title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_learning_curve.png", dpi=150)
    plt.close(fig)


def plot_confusion(name, cm, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(title=f"{name} - Confusion Matrix (Test)", xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def analyze_errors(name, items, probs, labels, out_dir, limit=12):
    """오분류를 신뢰도 높은 순(가장 확신하고 틀린 사례)으로 저장하고 혼동 쌍을 요약한다."""
    preds = probs.argmax(1)
    wrong = [i for i in range(len(labels)) if preds[i] != labels[i]]
    wrong.sort(key=lambda i: -probs[i, preds[i]])
    folder = out_dir / "misclassified" / name
    if folder.exists():
        shutil.rmtree(folder)  # 이전 실행 결과와 섞이지 않게 비움
    folder.mkdir(parents=True)

    samples = []
    for rank, i in enumerate(wrong[:limit], 1):
        true, pred, conf = CLASS_NAMES[labels[i]], CLASS_NAMES[preds[i]], float(probs[i, preds[i]])
        filename = f"{true}_{pred}_{conf:.3f}.png"
        if (folder / filename).exists():
            filename = f"{true}_{pred}_{conf:.3f}_{rank}.png"
        with Image.open(items[i][0]) as img:
            img.convert("RGB").save(folder / filename)
        samples.append({"file": filename, "source": items[i][0], "true": true, "pred": pred, "confidence": conf})

    pairs = Counter((CLASS_NAMES[labels[i]], CLASS_NAMES[preds[i]]) for i in wrong)
    top = [{"true": t, "pred": p, "count": c} for (t, p), c in pairs.most_common(5)]
    print(f"\n[{name}] 오분류 {len(wrong)}/{len(labels)}건")
    for row in top:
        print(f"  {row['true']} -> {row['pred']}: {row['count']}건")
    if not wrong:
        print("  오분류 없음. 데이터가 지나치게 쉽거나 누수가 없는지 --split session으로 확인하세요.")
    return {"num_errors": len(wrong), "top_confusions": top, "samples": samples}


def write_report_table(results, out_dir):
    lines = ["| 모델 | Accuracy | Macro P | Macro R | Macro F1 | 추론(ms) | 파라미터 수 |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} "
                     f"| {r['macro_f1']:.4f} | {r['inference_ms']:.2f} | {r['num_parameters']:,} |")
    (out_dir / "report_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def main():
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # 분할을 먼저 확정한 뒤, Train에만 증강 transform을 붙인다 (누수 방지)
    splits = split_dataset(args.data_dir, args.split, args.seed)
    distribution = {k: [sum(y == c for _, y in v) for c in range(NUM_CLASSES)] for k, v in splits.items()}
    for key, counts in distribution.items():
        print(f"{key:5s} {len(splits[key]):5d}장  클래스별 {counts}")
    (args.output_dir / "split.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")

    train_tf = build_transforms(args.img_size, True, args.hflip, args.rotation, args.brightness, args.contrast)
    eval_tf = build_transforms(args.img_size, False)

    results = {}
    for name in args.models:
        loaders = {"train": make_loader(splits["train"], train_tf, args, True),
                   "val": make_loader(splits["val"], eval_tf, args, False),
                   "test": make_loader(splits["test"], eval_tf, args, False)}
        ckpt_path, history, info = train_model(name, loaders, args, device)

        # Test 평가는 Validation 최고 체크포인트로 한 번만 수행
        model, _ = load_checkpoint(ckpt_path, device)
        probs, labels = predict(model, loaders["test"], device)
        preds = probs.argmax(1)
        class_ids = list(range(NUM_CLASSES))
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, labels=class_ids, average="macro", zero_division=0)
        cm = confusion_matrix(labels, preds, labels=class_ids)
        plot_history(name, history, args.output_dir)
        plot_confusion(name, cm, args.output_dir)

        results[name] = {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1),
            "inference_ms": measure_latency(model, args.img_size, device),
            "num_parameters": sum(p.numel() for p in model.parameters()),
            "per_class": classification_report(labels, preds, labels=class_ids, target_names=CLASS_NAMES,
                                               output_dict=True, zero_division=0),
            "confusion_matrix": np.asarray(cm).tolist(),
            "errors": analyze_errors(name, splits["test"], probs, labels, args.output_dir),
            "history": history, **info,
        }

        # 모델 하나가 끝날 때마다 저장
        summary = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "device": str(device), "processor": platform.processor()},
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "split_distribution": distribution,
            "results": results,
        }
        (args.output_dir / "metrics_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    write_report_table(results, args.output_dir)
    print(f"\n결과 저장 위치: {args.output_dir}")


if __name__ == "__main__":
    main()
