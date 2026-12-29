import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

from .protocol import Packet, Parser, encode


def sim(sensors):
    seq = 0
    while True:
        t = time.monotonic()
        a = 0.5 * math.sin(t)
        yield b"".join(encode(Packet(i, seq & 0xFFFF, int(t * 1e6) & 0xFFFFFFFF,
                                     math.cos(a / 2), math.sin(a / 2), 0, 0,
                                     int(2000 + 1500 * math.sin(t))))
                       for i in range(sensors))
        seq += 1
        time.sleep(0.01)


def serial_source(port):
    import serial
    from serial.tools import list_ports
    ports = [p.device for p in list_ports.comports()]
    if port not in ports:
        available = ", ".join(ports) if ports else "none detected"
        raise SystemExit(f"Serial port {port!r} was not found (available: {available}). "
                         "Connect the board and check Device Manager → Ports (COM & LPT).")
    with serial.Serial(port, 921600, timeout=0.05) as s:
        while True:
            yield s.read(s.in_waiting or 1)


def landmark_features(points):
    wrist = points[0]
    middle_base = points[9]
    scale = math.hypot(middle_base[0] - wrist[0], middle_base[1] - wrist[1])
    if scale < 1e-6:
        return None
    return [value for x, y, z in points for value in
            ((x - wrist[0]) / scale, (y - wrist[1]) / scale,
             (z - wrist[2]) / scale)]


def train_gesture_model(csv_paths, classifier_path):
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise SystemExit("Model training needs scikit-learn. Install with: "
                         "python -m pip install -r requirements-camera.txt") from exc

    features, labels = [], []
    counts = {}
    for filename in csv_paths:
        path = Path(filename)
        if not path.is_file():
            raise SystemExit(f"Training CSV not found: {path}")
        with path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                label = row.get("gesture_label", "unlabeled")
                if not label or label == "unlabeled":
                    continue
                try:
                    points = [tuple(float(row[f"landmark_{i}_{axis}"])
                                    for axis in ("x", "y", "z"))
                              for i in range(21)]
                except (KeyError, TypeError, ValueError):
                    continue
                vector = landmark_features(points)
                if vector is not None:
                    features.append(vector)
                    labels.append(label)
                    counts[label] = counts.get(label, 0) + 1

    if len(set(labels)) < 2:
        raise SystemExit("Need labeled samples from at least two gesture classes. "
                         "Capture rows by pressing 1=open_palm, 2=pinch, or 3=fist.")
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=42, n_jobs=-1)
    model.fit(features, labels)
    destination = Path(classifier_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"feature_version": 1, "model": model}, destination)
    print({"training_rows": len(labels), "classes": counts,
           "classifier": str(destination)})


def camera_capture(index, model_path, seconds, classifier_path=None):
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit("Camera mode needs optional packages. Install with: "
                         "python -m pip install -r requirements-camera.txt") from exc

    model = Path(model_path)
    if not model.is_file():
        raise SystemExit(f"Hand landmark model not found: {model}. "
                         "Download the model as described in README.md.")

    classifier = None
    if classifier_path:
        classifier_file = Path(classifier_path)
        if classifier_file.is_file():
            try:
                import joblib
            except ImportError as exc:
                raise SystemExit("Install camera dependencies with requirements-camera.txt") from exc
            bundle = joblib.load(classifier_file)
            if bundle.get("feature_version") != 1:
                raise SystemExit(f"Unsupported gesture classifier: {classifier_file}")
            classifier = bundle["model"]

    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    if not capture.isOpened():
        capture.release()
        raise SystemExit(f"Could not open camera {index}. Check Windows camera permissions "
                         "and close other apps using the camera.")

    Path("data").mkdir(exist_ok=True)
    path = Path("data") / f"camera_{datetime.now():%Y%m%d_%H%M%S}.csv"
    options = mp.tasks.BaseOptions(model_asset_path=str(model.resolve()))
    landmarker_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=options, running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2)
    header = ["time_ms", "hand", "gesture_label", "model_prediction",
              "prediction_confidence", "pinch_distance_norm", "pinch_level_estimate",
              "pinch_count", "virtual_gripper"] + [
        f"landmark_{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
    started = time.monotonic()
    rows = 0
    pinch_count = 0
    gripper_closed = False
    pinch_states = {}
    frame_number = 0
    gesture_label = "unlabeled"
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(landmarker_options) as tracker, \
                path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise SystemExit("Camera stopped returning frames.")
                frame = cv2.flip(frame, 1)
                elapsed = time.monotonic() - started
                frame_number += 1
                if seconds and elapsed >= seconds:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int(elapsed * 1000)
                result = tracker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
                for hand_i, landmarks in enumerate(result.hand_landmarks):
                    wrist, thumb, index_tip, middle_base = (
                        landmarks[0], landmarks[4], landmarks[8], landmarks[9])
                    scale = math.hypot(wrist.x - middle_base.x, wrist.y - middle_base.y)
                    pinch = math.hypot(thumb.x - index_tip.x, thumb.y - index_tip.y) / max(scale, 1e-6)
                    if pinch <= 0.25:
                        pinch_level = "strong"
                    elif pinch <= 0.60:
                        pinch_level = "medium"
                    else:
                        pinch_level = "weak"
                    handedness = "unknown"
                    if hand_i < len(result.handedness) and result.handedness[hand_i]:
                        handedness = result.handedness[hand_i][0].category_name
                    points = [(point.x, point.y, point.z) for point in landmarks]
                    prediction, confidence = "", ""
                    if classifier:
                        vector = landmark_features(points)
                        if vector is not None:
                            probabilities = classifier.predict_proba([vector])[0]
                            best = int(probabilities.argmax())
                            prediction = str(classifier.classes_[best])
                            confidence = f"{probabilities[best]:.3f}"
                    state = pinch_states.setdefault(handedness, {
                        "active": False, "close_frames": 0, "open_frames": 0,
                        "last_seen": frame_number})
                    state["last_seen"] = frame_number
                    if pinch <= 0.25:
                        state["close_frames"] += 1
                        state["open_frames"] = 0
                        if state["close_frames"] >= 3 and not state["active"]:
                            pinch_count += 1
                            gripper_closed = not gripper_closed
                            state["active"] = True
                    elif pinch > 0.35:
                        state["open_frames"] += 1
                        state["close_frames"] = 0
                        if state["open_frames"] >= 3:
                            state["active"] = False
                    else:
                        state["close_frames"] = 0
                        state["open_frames"] = 0
                    gripper_command = "CLOSE" if gripper_closed else "OPEN"
                    writer.writerow([timestamp_ms, handedness, gesture_label, prediction,
                                     confidence, f"{pinch:.5f}", pinch_level, pinch_count,
                                     gripper_command] + [
                        value for point in landmarks for value in
                        (f"{point.x:.6f}", f"{point.y:.6f}", f"{point.z:.6f}")])
                    rows += 1
                    cv2.putText(frame, f"{handedness} pinch={pinch_level} | count={pinch_count}",
                                (20, 35 + hand_i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
                    if prediction:
                        cv2.putText(frame, f"model: {prediction} ({confidence})",
                                    (20, 65 + hand_i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65, (255, 200, 0), 2)
                    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6),
                                 (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
                                 (9, 13), (13, 14), (14, 15), (15, 16), (13, 17),
                                 (17, 18), (18, 19), (19, 20), (0, 17)):
                        p1, p2 = landmarks[a], landmarks[b]
                        h, w = frame.shape[:2]
                        cv2.line(frame, (int(p1.x * w), int(p1.y * h)),
                                 (int(p2.x * w), int(p2.y * h)), (0, 220, 0), 2)
                    h, w = frame.shape[:2]
                    for point in landmarks:
                        cv2.circle(frame, (int(point.x * w), int(point.y * h)), 3,
                                   (0, 0, 255), -1)
                for state in pinch_states.values():
                    if frame_number - state["last_seen"] > 10:
                        state["active"] = False
                        state["close_frames"] = 0
                        state["open_frames"] = 0
                gripper_command = "CLOSE" if gripper_closed else "OPEN"
                gripper_color = (0, 0, 255) if gripper_closed else (0, 220, 0)
                cv2.putText(frame, f"Virtual gripper: {gripper_command}", (20, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, gripper_color, 2)
                cv2.putText(frame, f"Total pinches: {pinch_count}", (20, 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Training label: {gesture_label}", (20, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(frame, "1=open palm  2=pinch  3=fist  0=unlabeled  Q=stop",
                            (20, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("GloveMotion Lab - Camera Tracking", frame)
                output.flush()
                key = cv2.waitKey(1) & 0xFF
                if key == ord("1"):
                    gesture_label = "open_palm"
                elif key == ord("2"):
                    gesture_label = "pinch"
                elif key == ord("3"):
                    gesture_label = "fist"
                elif key == ord("0"):
                    gesture_label = "unlabeled"
                elif key in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    print({"camera_rows": rows, "pinch_count": pinch_count,
           "virtual_gripper": "CLOSE" if gripper_closed else "OPEN", "csv": str(path),
           "seconds": round(time.monotonic() - started, 2)})


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sim", action="store_true")
    src.add_argument("--port")
    src.add_argument("--replay")
    src.add_argument("--camera", type=int, metavar="INDEX",
                     help="capture hand landmarks from a webcam (usually index 0)")
    src.add_argument("--train", nargs="+", metavar="CSV",
                     help="train a gesture classifier from labeled camera CSV files")
    ap.add_argument("--model", default="models/hand_landmarker.task",
                    help="MediaPipe Hand Landmarker .task model path")
    ap.add_argument("--classifier", default="models/gesture_classifier.joblib",
                    help="gesture classifier path for training or live prediction")
    ap.add_argument("--sensors", type=int, default=5)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    if args.camera is not None:
        camera_capture(args.camera, args.model, args.seconds, args.classifier)
        return
    if args.train:
        train_gesture_model(args.train, args.classifier)
        return

    parser, count, start, shown = Parser(), 0, time.monotonic(), 0
    if args.replay:
        chunks, raw_file = [Path(args.replay).read_bytes()], None
    else:
        chunks = sim(args.sensors) if args.sim else serial_source(args.port)
        Path("data").mkdir(exist_ok=True)
        path = Path("data") / f"{datetime.now():%Y%m%d_%H%M%S}.bin"
        raw_file = path.open("wb")
    try:
        for chunk in chunks:
            if raw_file:
                raw_file.write(chunk)
            packets = parser.feed(chunk)
            count += len(packets)
            now = time.monotonic()
            if args.view and packets and now - shown > 0.1:
                p, shown = packets[-1], now
                print(f"id {p.sensor_id} q=({p.qw:.2f},{p.qx:.2f},{p.qy:.2f},{p.qz:.2f}) force {p.force}")
            if args.seconds and now - start >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stats = {"packets": count, "lost": parser.lost, "bad": parser.bad,
                 "seconds": round(time.monotonic() - start, 2)}
        if raw_file:
            raw_file.close()
            path.with_suffix(".json").write_text(json.dumps(stats))
        print(stats)


if __name__ == "__main__":
    main()
