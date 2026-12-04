"""실시간 웹캠 ROI 추론 + 가상악기 재생.

키: m 뮤트 토글 / n 모델 전환 / q 종료
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from common import (CLASS_NAMES, OUTPUT_DIR, SOUND_DIR, add_roi_args, open_camera,
                    put_text, roi_box)

WINDOW = "Air Synth"
SAMPLE_RATE = 44100
LOOP_SECONDS = 2.0

# 클래스 ID -> (화면 표시명, WAV 파일명, 구성음 주파수 Hz, 음색)
SOUNDS = {
    1: ("C Major (C4-E4-G4)", "c_major.wav", [261.63, 329.63, 392.00], "keys"),
    2: ("A Minor (A3-C4-E4)", "a_minor.wav", [220.00, 261.63, 329.63], "keys"),
    3: ("F Major (F3-A3-C4)", "f_major.wav", [174.61, 220.00, 261.63], "keys"),
    4: ("G Major (G3-B3-D4)", "g_major.wav", [196.00, 246.94, 293.66], "keys"),
    5: ("Synth Pad (Octave C)", "synth_pad.wav", [130.81, 261.63, 329.63, 392.00, 523.25], "pad"),
}


# ------------------------------------------------------------------ 신스 파형 생성
def synthesize(freqs, voice: str) -> np.ndarray:
    """가산 합성(additive synthesis)으로 이음새 없이 반복되는 16bit 파형을 만든다.

    모든 주파수를 '루프 길이 안에 정수 번 진동'하도록 반올림하면 끝과 처음이 이어진다.
    어택/릴리즈는 재생 시 페이드로 처리한다.
    """
    t = np.arange(int(SAMPLE_RATE * LOOP_SECONDS)) / SAMPLE_RATE

    def sine(f):
        return np.sin(2 * np.pi * (round(f * LOOP_SECONDS) / LOOP_SECONDS) * t)

    signal = np.zeros_like(t)
    for f in freqs:
        if voice == "pad":
            # 살짝 어긋난(detune) 세 오실레이터 -> 두꺼운 코러스 느낌
            for detune in (-1.0, 0.0, 1.0):
                for k in (1, 2, 3, 4):
                    signal += sine(f * k + detune) / (k ** 1.6)
        else:
            # 배음을 점점 약하게 더한 오르간/건반 음색
            for k, amp in ((1, 1.0), (2, 0.4), (3, 0.2), (4, 0.1)):
                signal += amp * sine(f * k)
    if voice == "pad":
        signal *= 0.8 + 0.2 * sine(0.5)  # 느린 트레몰로(LFO)
    signal /= np.max(np.abs(signal))
    return (signal * 0.6 * 32767).astype("<i2")


def ensure_sounds(folder: Path = SOUND_DIR) -> dict:
    """없는 WAV만 생성한다. 사용자가 같은 이름으로 넣은 파일은 그대로 사용."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for class_id, (_, filename, freqs, voice) in SOUNDS.items():
        path = folder / filename
        if not path.exists():
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(synthesize(freqs, voice).tobytes())
            print(f"사운드 생성: {path.name}")
        paths[class_id] = path
    return paths


# ------------------------------------------------------------------ 사운드 재생
class AudioPlayer:
    """pygame -> winsound(Windows) -> 시스템 명령(afplay/paplay/aplay) -> 무음 순으로 폴백."""

    def __init__(self, paths: dict, enabled: bool = True):
        self.paths = paths
        self.current = None
        self.process = None
        self.backend = "none"
        self.status = "audio off"
        if enabled:
            self._init_backend()

    def _init_backend(self):
        try:
            import pygame

            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=512)
            self.pygame = pygame
            self.clips = {k: pygame.mixer.Sound(str(p)) for k, p in self.paths.items()}
            self.backend = self.status = "pygame"
            return
        except Exception as e:
            print(f"pygame 오디오 사용 불가: {e}")
        if sys.platform == "win32":
            self.backend = self.status = "winsound"
            return
        for command in ("afplay", "paplay", "aplay"):
            if shutil.which(command):
                self.command = command
                self.backend = self.status = command
                return
        self.status = "no audio device (silent)"
        print("재생 가능한 오디오 백엔드가 없어 화면 표시만 합니다.")

    def play(self, class_id):
        """class_id의 소리를 반복 재생. None이면 정지."""
        if class_id == self.current:
            return
        self.stop()
        if class_id not in self.paths:
            return
        self.current = class_id
        try:
            if self.backend == "pygame":
                self.clips[class_id].play(loops=-1, fade_ms=40)
            elif self.backend == "winsound":
                import winsound

                winsound.PlaySound(str(self.paths[class_id]),
                                   winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
            elif self.backend != "none":
                self._spawn()
        except Exception as e:
            self._fail(e)

    def _spawn(self):
        self.process = subprocess.Popen([self.command, str(self.paths[self.current])],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def tick(self):
        """시스템 명령 백엔드는 한 번만 재생하므로 끝나면 다시 시작한다."""
        if self.process is None or self.process.poll() is None:
            return
        if self.process.returncode != 0:
            self._fail(f"{self.command} 종료 코드 {self.process.returncode}")
            return
        try:
            self._spawn()
        except Exception as e:
            self._fail(e)

    def stop(self):
        try:
            if self.backend == "pygame":
                self.pygame.mixer.fadeout(80)
            elif self.backend == "winsound":
                import winsound

                winsound.PlaySound(None, 0)
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=1)
        except Exception as e:
            print(f"오디오 정지 실패: {e}")
        self.process = None
        self.current = None

    def _fail(self, error):
        print(f"오디오 재생 실패, 무음 모드로 전환: {error}")
        self.backend, self.status = "none", "audio error (silent)"
        self.process = None


# ------------------------------------------------------------------ 채터링 방지
class GestureStabilizer:
    """신뢰도 >= threshold인 같은 클래스가 N프레임 연속이면 활성 제스처로 확정.

    확신 없는 프레임이 release_frames번 연속되면 활성 상태를 해제한다.
    그보다 짧은 흔들림에는 기존 소리를 유지한다.
    """

    def __init__(self, threshold=0.75, frames=3, release_frames=10):
        self.threshold, self.frames, self.release_frames = threshold, frames, release_frames
        self.reset()

    def reset(self):
        self.candidate, self.streak, self.low_streak, self.active = None, 0, 0, None

    def update(self, class_id: int, confidence: float):
        if confidence < self.threshold:
            self.candidate, self.streak = None, 0
            self.low_streak += 1
            if self.low_streak >= self.release_frames:
                self.active = None
            return self.active
        self.low_streak = 0
        if class_id == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = class_id, 1
        if self.streak >= self.frames:
            self.active = class_id
        return self.active


# ------------------------------------------------------------------ 추론
class Classifier:
    def __init__(self, checkpoint: Path):
        import torch
        from PIL import Image

        from models import build_transforms, load_checkpoint

        self.torch, self.Image = torch, Image
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        self.name = ckpt["model_name"]
        self.transform = build_transforms(ckpt["img_size"], train=False)
        print(f"모델 로드: {self.name} ({self.device})")

    def predict(self, roi_bgr):
        """(확률 배열, 전처리+추론 지연 ms). 학습의 평가용 전처리와 동일하다."""
        start = time.perf_counter()
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        x = self.transform(self.Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            probs = self.torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        return probs, (time.perf_counter() - start) * 1000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Air Synth 실시간 실행")
    p.add_argument("--model", choices=["mobilenet_v2", "custom_cnn"], default="mobilenet_v2")
    p.add_argument("--checkpoint", type=Path, help="기본값: outputs/<model>_best.pt")
    # ---- 실시간 튜닝 값 ----
    p.add_argument("--threshold", type=float, default=0.75, help="신뢰도 임계값")
    p.add_argument("--frames", type=int, default=3, help="확정에 필요한 연속 프레임 수")
    p.add_argument("--release-frames", type=int, default=10, help="저신뢰 프레임이 이만큼 이어지면 정지")
    p.add_argument("--step", type=int, default=1, help="몇 프레임마다 추론할지")
    p.add_argument("--no-audio", action="store_true")
    add_roi_args(p)
    args = p.parse_args(argv)
    if not 0 <= args.threshold <= 1 or min(args.frames, args.release_frames, args.step) < 1:
        p.error("threshold는 0~1, frames/release-frames/step은 1 이상이어야 합니다.")
    return args


def draw_overlay(view, box, probs, active, args, info):
    x1, y1, x2, y2 = box
    best = int(np.argmax(probs))
    conf = float(probs[best])
    passed = conf >= args.threshold
    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0) if passed else (0, 165, 255), 2)
    put_text(view, f"Pred: {CLASS_NAMES[best]}  {conf:.2f}", (10, 30), scale=0.75, thickness=2)
    # 신뢰도 바 + 임계값 위치(흰 선)
    cv2.rectangle(view, (10, 45), (230, 62), (60, 60, 60), -1)
    cv2.rectangle(view, (10, 45), (10 + int(220 * conf), 62), (0, 255, 0) if passed else (0, 165, 255), -1)
    tx = 10 + int(220 * args.threshold)
    cv2.line(view, (tx, 42), (tx, 65), (255, 255, 255), 2)

    if info["muted"]:
        playing = "MUTED"
    elif active in SOUNDS:
        playing = SOUNDS[active][0]
    else:
        playing = "Stop (Fist)" if active == 0 else "Waiting"
    put_text(view, f"Now: {playing}", (10, 95), (0, 255, 255), 0.7, 2)
    put_text(view, f"Stable: {info['streak']}/{args.frames}", (10, 122))
    put_text(view, f"FPS {info['fps']:.1f} | infer {info['latency']:.1f} ms", (10, 147))
    put_text(view, f"Model: {info['model']}", (10, 172), scale=0.5)
    put_text(view, f"Audio: {info['audio']}", (10, 194), scale=0.5)
    h = view.shape[0]
    put_text(view, "m: mute | n: switch model | q: quit", (10, h - 12), scale=0.5)
    if info["message"]:
        put_text(view, info["message"], (10, h - 36), (0, 165, 255), 0.5)


def main(argv=None):
    args = parse_args(argv)
    checkpoint = args.checkpoint or OUTPUT_DIR / f"{args.model}_best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"체크포인트가 없습니다: {checkpoint}\n먼저 python train_eval.py 를 실행하세요.")
    classifier = Classifier(checkpoint)
    if classifier.name != args.model:
        print(f"주의: 체크포인트의 모델({classifier.name})을 사용합니다.")

    player = AudioPlayer(ensure_sounds(), enabled=not args.no_audio)
    stabilizer = GestureStabilizer(args.threshold, args.frames, args.release_frames)
    cap = open_camera(args.camera)
    muted, frame_index, fps, latency = False, 0, 0.0, 0.0
    probs = np.zeros(len(CLASS_NAMES))
    message, message_until = "", 0.0
    previous = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못해 종료합니다.")
                break
            frame = cv2.flip(frame, 1)  # 수집 때와 같은 거울 모드
            box = roi_box(frame.shape, args.roi_ratio, args.roi_side)
            if frame_index % args.step == 0:
                probs, latency = classifier.predict(frame[box[1]:box[3], box[0]:box[2]])
                # N은 '추론한 프레임' 기준
                stabilizer.update(int(probs.argmax()), float(probs.max()))
            frame_index += 1

            # Fist(0)와 대기(None)는 SOUNDS에 없으므로 정지된다
            player.play(None if muted else stabilizer.active)
            player.tick()

            now = time.perf_counter()
            instant = 1.0 / max(now - previous, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            previous = now

            draw_overlay(frame, box, probs, stabilizer.active, args, {
                "muted": muted, "streak": min(stabilizer.streak, args.frames), "fps": fps,
                "latency": latency, "model": classifier.name, "audio": player.status,
                "message": message if time.time() < message_until else ""})
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                muted = not muted
            elif key == ord("n"):
                other = "custom_cnn" if classifier.name == "mobilenet_v2" else "mobilenet_v2"
                try:
                    classifier = Classifier(OUTPUT_DIR / f"{other}_best.pt")
                    stabilizer.reset()
                    frame_index = 0
                    message = f"Switched to {other}"
                except Exception as e:
                    print(f"모델 전환 실패: {e}")
                    message = f"Cannot load {other}"
                message_until = time.time() + 2.0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        player.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
