"""Air harp. Run: python air_harp.py (Q quits, C clears)."""
import math
import random
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
         (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
AA = cv2.LINE_AA
_sparks = []  # [x, y, vx, vy, life]


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in BONES:
        cv2.line(frame, pts[a], pts[b], (40, 190, 40), 2, AA)
    for p in pts:
        cv2.circle(frame, p, 4, (20, 20, 200), -1, AA)
    cv2.circle(frame, pts[8], 7, (40, 40, 230), -1, AA)
    cv2.circle(frame, pts[8], 7, (255, 255, 255), 2, AA)


def _string(layer, start, end, age):
    sx, sy = start
    dx, dy = end[0] - sx, end[1] - sy
    length = max(math.hypot(dx, dy), 1)
    nx, ny = -dy / length, dx / length
    if ny > 0:  # ticks point upward
        nx, ny = -nx, -ny

    def curve(offset):
        return np.array([(sx + dx * u + nx * offset * math.sin(math.pi * u),
                          sy + dy * u + ny * offset * math.sin(math.pi * u))
                         for u in np.linspace(0, 1, 40)], np.int32)

    ringing = 0 <= age < 1.2
    amp = 16 * math.exp(-3 * age) * math.cos(40 * age) if ringing else 0
    if ringing:  # ghost copies give the vibration blur
        for k in (-1.0, -0.5, 0.5):
            cv2.polylines(layer, [curve(amp * k)], False, (150, 170, 130), 1, AA)
    cv2.polylines(layer, [curve(amp)], False, (235, 255, 230), 2, AA)
    # ruler ticks, every fifth one longer
    for i in range(1, int(length // 14)):
        u = i * 14 / length
        x, y = sx + dx * u, sy + dy * u
        size = 9 if i % 5 == 0 else 5
        cv2.line(layer, (int(x), int(y)),
                 (int(x + nx * size), int(y + ny * size)), (170, 200, 180), 1, AA)
    for x, y in (start, end):
        cv2.circle(layer, (x, y), 5, (240, 255, 235), 1, AA)
        cv2.line(layer, (int(x - nx * 11), int(y - ny * 11)),
                 (int(x + nx * 11), int(y + ny * 11)), (200, 230, 210), 1, AA)


def draw_harp(frame, strings, drawing, now):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)

    def px(p):
        return int(p[0] * w), int(p[1] * h)

    for s in strings:
        start, end = px(s["start"]), px(s["end"])
        played = s.get("played_at", -10.0)
        _string(layer, start, end, now - played)
        if played != s.get("sparked_at", -10.0):  # new pluck: burst once
            s["sparked_at"] = played
            for _ in range(40):
                u = random.random()
                _sparks.append([start[0] + (end[0] - start[0]) * u,
                                start[1] + (end[1] - start[1]) * u,
                                random.uniform(-3, 3), random.uniform(-5, 1), 1.0])
    for d in drawing.values():
        _string(layer, px(d["start"]), px(d["end"]), -1)

    for p in _sparks:
        x, y = int(p[0]), int(p[1])
        c = int(255 * p[4])
        cv2.line(layer, (x, y), (int(x - p[2]), int(y - p[3])), (c, c, c), 2, AA)
        p[0] += p[2]
        p[1] += p[3]
        p[3] += 0.25
        p[4] -= 0.06
    _sparks[:] = [p for p in _sparks if p[4] > 0]

    small = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h))
    cv2.addWeighted(frame, 1.0, glow, 1.2, 0, frame)
    cv2.add(frame, layer, frame)


def play(frequency):
    if sys.platform == "win32":
        import winsound
        threading.Thread(target=winsound.Beep, args=(frequency, 140), daemon=True).start()


def pitch(length):
    midi = max(40, min(88, round(69 + 12 * math.log2(0.55 / max(length, 0.12)))))
    return round(440 * 2 ** ((midi - 69) / 12))


def seg_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-12)
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def crosses(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def main():
    import mediapipe as mp

    model = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    if not model.is_file():
        raise SystemExit(f"Model not found: {model}")
    camera = cv2.VideoCapture(0, getattr(cv2, "CAP_DSHOW", 0))
    if not camera.isOpened():
        raise SystemExit("Could not open camera 0. Close other apps that use it.")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
    strings, drawing, previous = [], {}, {}
    started = time.monotonic()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            stamp = int((time.monotonic() - started) * 1000)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = tracker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp)
            for i, marks in enumerate(result.hand_landmarks):
                hand = result.handedness[i][0].category_name
                thumb, index = marks[4], marks[8]
                scale = math.hypot(marks[0].x - marks[9].x, marks[0].y - marks[9].y)
                pinch = math.hypot(thumb.x - index.x, thumb.y - index.y) / max(scale, 1e-6)
                tip_now = (index.x, index.y)
                if pinch <= 0.25 and hand not in drawing:
                    drawing[hand] = {"start": tip_now, "end": tip_now}
                elif pinch <= 0.35 and hand in drawing:
                    drawing[hand]["end"] = tip_now
                elif pinch > 0.42 and hand in drawing:
                    new = drawing.pop(hand)
                    length = math.dist(new["start"], new["end"]) * 2
                    if length >= 0.12:
                        new["frequency"] = pitch(length)
                        strings.append(new)
                for tip in (8, 12, 16, 20):
                    point = (marks[tip].x, marks[tip].y)
                    old = previous.get((hand, tip))
                    previous[(hand, tip)] = point
                    if old is None or math.dist(point, old) <= 0.025:
                        continue
                    for s in strings:
                        a, b = s["start"], s["end"]
                        near = (seg_distance(point, a, b) < 0.018
                                and seg_distance(old, a, b) > 0.022)
                        now = time.monotonic()
                        if (crosses(old, point, a, b) or near) and now - s.get("played_at", 0) > 0.18:
                            s["played_at"] = now
                            play(s["frequency"])
                            break
                draw_hand(frame, marks)
            draw_harp(frame, strings, drawing, time.monotonic())
            cv2.imshow("Air Harp", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                strings.clear()
                drawing.clear()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()