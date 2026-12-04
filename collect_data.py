"""웹캠 ROI를 캡처해 dataset/<class_id>/ 에 저장한다.

키: 0~5 저장(누르고 있으면 연속 저장) / n 새 촬영 세션 / q 종료
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import cv2

from common import (CLASS_NAMES, DATASET_DIR, NUM_CLASSES, add_roi_args, list_images,
                    open_camera, put_text, roi_box, save_image)

WINDOW = "Air Synth - Data Collection"


def new_session_id() -> str:
    return "s" + datetime.now().strftime("%Y%m%d%H%M%S%f")


def parse_args():
    p = argparse.ArgumentParser(description="손 제스처 데이터 수집")
    add_roi_args(p)
    p.add_argument("--save-size", type=int, default=224, help="저장 이미지 한 변 크기")
    p.add_argument("--interval", type=float, default=0.15, help="같은 클래스 연속 저장 최소 간격(초)")
    return p.parse_args()


def main():
    args = parse_args()
    for i in range(NUM_CLASSES):
        (DATASET_DIR / str(i)).mkdir(parents=True, exist_ok=True)
    counts = [len(list_images(DATASET_DIR / str(i))) for i in range(NUM_CLASSES)]

    cap = open_camera(args.camera)
    session, counter = new_session_id(), 0
    last_saved = [0.0] * NUM_CLASSES
    message, flash_until, message_until = "", 0.0, 0.0
    selected = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못해 종료합니다.")
                break
            frame = cv2.flip(frame, 1)  # 거울 모드 (air_synth.py와 동일해야 함)
            x1, y1, x2, y2 = roi_box(frame.shape, args.roi_ratio, args.roi_side)
            roi = frame[y1:y2, x1:x2].copy()  # 오버레이를 그리기 전에 복사
            view = frame.copy()
            now = time.time()

            color = (0, 255, 255) if now < flash_until else (0, 255, 0)
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 6 if now < flash_until else 2)
            put_text(view, "0-5: save | n: new session | q: quit", (10, 25))
            mode = "-" if selected is None else f"{selected} {CLASS_NAMES[selected]}"
            put_text(view, f"Selected: {mode}", (10, 50), (0, 255, 255))
            for i, name in enumerate(CLASS_NAMES):
                put_text(view, f"[{i}] {name}: {counts[i]}", (10, 85 + 25 * i),
                         (0, 255, 255) if i == selected else (255, 255, 255))
            put_text(view, f"Session: {session[-12:]}", (10, view.shape[0] - 40), scale=0.5)
            if now < message_until:
                put_text(view, message, (10, view.shape[0] - 15), (0, 255, 0))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                session = new_session_id()
                message, message_until = "New session started", now + 1.5
            elif ord("0") <= key < ord("0") + NUM_CLASSES:
                selected = key - ord("0")
                if now - last_saved[selected] < args.interval:
                    continue
                counter += 1
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = DATASET_DIR / str(selected) / f"{session}_{stamp}_{counter:05d}.png"
                resized = cv2.resize(roi, (args.save_size, args.save_size), interpolation=cv2.INTER_AREA)
                if save_image(path, resized):
                    counts[selected] += 1
                    last_saved[selected] = now
                    message, flash_until = f"Saved: {selected} {CLASS_NAMES[selected]}", now + 0.12
                else:
                    message = "SAVE FAILED"
                    print(f"저장 실패: {path}")
                message_until = now + 1.0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("클래스별 이미지 수:", dict(zip(CLASS_NAMES, counts)))


if __name__ == "__main__":
    main()
