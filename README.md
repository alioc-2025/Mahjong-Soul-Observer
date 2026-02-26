# Mahjong Soul Observer（雀魂观测者）

A real-time computer vision tool for [Mahjong Soul (雀魂)](https://mahjongsoul.com/), capable of detecting and recognizing tiles on the game board using YOLO and a custom status model.

## Features

- Real-time screen capture and tile detection via YOLO
- Game board region configuration with perspective correction
- Player status recognition (game state, seat wind, scores, etc.)
- Simple GUI for monitoring and configuration

## Tech Stack

- Python, OpenCV, Tkinter
- YOLOv8 (Ultralytics)
- PyTorch (custom status classifier)

## Status

> **This project is still under active development. APIs, configs, and model formats may change without notice.**

## Quick Start

```bash
pip install -r requirements.txt
python script/gui_app.py
```

> Model weights are not included in this repo. Place your trained weights under `model/`.
