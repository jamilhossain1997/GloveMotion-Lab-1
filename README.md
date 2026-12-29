# GloveMotion Lab

A personal wearable sensing prototype for exploring how human motion and contact data can be collected for robotics model training. The project pairs finger orientation measurements from IMUs with grip pressure readings from an FSR400 sensor, then streams timestamped packets to a host computer for capture and inspection.

## Project background

The hardware and software work included:

- An ESP32-S3 prototype integrating an FSR400 for grip force measurement.
- Linux host software adapted for the IMU modules, including calibration and fixes for angle interpretation and display issues in the supplied software.
- A real-time stream intended to synchronize IMU readings and FSR measurements.

This is the second hardware architecture. The first explored magnetic-field sensing with an ESP32-S3, PCA9548A, and MLX90393, but offered limited precision for tracking force and finger position. Building and testing both approaches took about seven days.

## Sensors

- **IMU modules:** measure angular velocity and acceleration. With sensor fusion, they can provide orientation (pitch, roll, and yaw) for finger segments, supporting reconstruction of hand motion.
- **FSR400:** a piezoresistive force-sensitive resistor. Its resistance decreases as force is applied, allowing the prototype to estimate grip pressure.

The IMU modules and control chip are CZ057 modules purchased online: [product reference](https://lnkd.in/gFRdaAxZ).

## Current repository status

The repository contains ESP32-S3 firmware, a Python serial capture and replay tool, a packet parser, and a simulator. The firmware currently reads one FSR400 and sends one IMU quaternion field; `readImu()` is a placeholder that sends an identity quaternion. Connect the actual IMU driver there before treating hardware captures as motion data. The host simulator can generate packets for multiple sensor IDs for software development.

## Setup and use

Install the Python dependencies:

```sh
pip install -r requirements.txt
```

Run a short simulated capture:

```sh
PYTHONPATH=host python -m glove.capture --sim --seconds 5
```

Capture from a serial device, or add `--view` to print a live packet summary:

```sh
PYTHONPATH=host python -m glove.capture --port COM5 --view
```

Replay a binary capture:

```sh
PYTHONPATH=host python -m glove.capture --replay data/<file>.bin
```

### Webcam gesture lab

The camera mode records 21 hand landmarks per detected hand, estimates thumb-to-index pinch distance, counts pinches, and toggles a virtual gripper. Pinch levels describe finger closeness, not grip force.

Install camera and training packages:

```sh
python -m pip install -r requirements-camera.txt
```

Download the MediaPipe Hand Landmarker model into `models/hand_landmarker.task` (Git Bash):

```sh
mkdir -p models
curl -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o models/hand_landmarker.task
```

Start the webcam (camera index `0` is usually the built-in camera):

```sh
PYTHONPATH=host python -m glove.capture --camera 0
```

While the preview is open, press `1` to label frames `open_palm`, `2` for `pinch`, `3` for `fist`, or `0` to stop labeling. Hold each pose and move it around a little to collect varied examples. Press `q` or `Esc` to stop. Each session is saved to a timestamped CSV in `data/`.

Train a small Random Forest classifier from labeled CSV files:

```sh
PYTHONPATH=host python -m glove.capture --train data/camera_*.csv
```

Run the camera again to see live predictions and confidence:

```sh
PYTHONPATH=host python -m glove.capture --camera 0
```

The trained classifier is saved at `models/gesture_classifier.joblib` and loaded automatically in camera mode. A first useful dataset should include several short sessions for every class, with different hand positions and lighting. The model recognizes the three labels you record; the MediaPipe hand landmarker itself is pretrained. If the camera cannot open, check Windows camera permissions and close apps that may already be using it.

Live serial captures are saved under `data/` as `.bin` packet streams with a `.json` summary. See [docs/protocol.md](docs/protocol.md) for the packet format.

## Basic wiring

Connect the FSR400 in a voltage divider: FSR400 between 3V3 and GPIO4, with a 10k-ohm resistor between GPIO4 and GND. The firmware samples GPIO4 as a 12-bit analog input.
# GloveMotion-Lab-1
