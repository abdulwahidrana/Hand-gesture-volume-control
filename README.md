# Hand Gesture Volume Controller

A macOS Python project that controls system volume with hand gestures using OpenCV, MediaPipe, NumPy, and AppleScript.

## Features

- Real-time webcam hand tracking
- MediaPipe 21-point hand landmarks
- Thumb tip and index finger tip distance tracking
- Distance mapped to macOS output volume from 0% to 100%
- Pinch gesture mutes volume
- Wide-open gesture sets volume to 100%
- Live hand landmarks, fingertip line, volume bar, percentage text, and FPS counter

## Requirements

- macOS
- Python 3.10 or newer recommended
- Webcam access permission for your terminal or IDE

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Press `q` in the webcam window to quit.

## How It Works

The app tracks MediaPipe hand landmarks `4` and `8`, which correspond to the thumb tip and index finger tip. It calculates the Euclidean distance between those points with NumPy, maps the distance to a volume percentage, and sends the mapped value to macOS with:

```python
os.system('osascript -e "set volume output volume X"')
```

Where `X` is the current mapped volume percentage.
