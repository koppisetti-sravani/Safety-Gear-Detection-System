# Factory Gear Detection System - Synthetic Dataset Generator

This project generates a synthetic dataset for detecting safety gear compliance (helmets, vests, both, or none) in factory environments.  
The dataset is intended for training object detection models such as YOLO.

## Features
- Generates 200+ synthetic images using OpenCV.
- Four classes:
  0. `no_gear`
  1. `helmet_only`
  2. `vest_only`
  3. `helmet_and_vest`
- YOLO format label files for each image.
- Automatic train/validation split (80/20).
- Saves dataset structure compatible with YOLO training.

## Dataset Structure
