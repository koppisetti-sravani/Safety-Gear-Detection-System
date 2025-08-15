import os
import cv2
import numpy as np
import random
from tqdm import tqdm

NUM_IMAGES = 200
IMAGE_SIZE = (640, 480)
TRAIN_SPLIT = 0.8
SAVE_DIR = "datasets/safety_dataset"
CLASSES = ["no_gear", "helmet_only", "vest_only", "helmet_and_vest"]

for split in ['train', 'val']:
    os.makedirs(f"{SAVE_DIR}/images/{split}", exist_ok=True)
    os.makedirs(f"{SAVE_DIR}/labels/{split}", exist_ok=True)

def yolo_format(x, y, w, h, img_w, img_h):
    return [x / img_w, y / img_h, w / img_w, h / img_h]

def draw_person(img, with_helmet=False, with_vest=False):
    img_h, img_w = img.shape[:2]
    x = random.randint(100, img_w - 150)
    y = random.randint(50, img_h - 180)
    w, h = 40, 100
    color = (100, 100, 100)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    if with_helmet:
        cv2.circle(img, (x + w // 2, y - 10), 15, (0, 255, 255), -1)
    if with_vest:
        vest_top_left = (x, y + 20)
        vest_bottom_right = (x + w, y + 60)
        cv2.rectangle(img, vest_top_left, vest_bottom_right, (255, 165, 0), -1)
    return (x + w // 2, y + h // 2, w, h)

print("[INFO] Generating synthetic dataset...")
for i in tqdm(range(NUM_IMAGES)):
    img = np.ones((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8) * 255
    num_persons = random.randint(1, 3)
    labels = []
    for _ in range(num_persons):
        label_idx = random.randint(0, 3)
        with_helmet = label_idx in [1, 3]
        with_vest = label_idx in [2, 3]
        cx, cy, w, h = draw_person(img, with_helmet, with_vest)
        yolo_box = yolo_format(cx, cy, w, h, IMAGE_SIZE[0], IMAGE_SIZE[1])
        labels.append(f"{label_idx} {' '.join(map(str, yolo_box))}")
    split = "train" if i < NUM_IMAGES * TRAIN_SPLIT else "val"
    img_name = f"synthetic_{i:04d}.jpg"
    label_name = img_name.replace(".jpg", ".txt")
    cv2.imwrite(f"{SAVE_DIR}/images/{split}/{img_name}", img)
    with open(f"{SAVE_DIR}/labels/{split}/{label_name}", "w") as f:
        f.write("\n".join(labels))

yaml_content = f"""path: {SAVE_DIR}
train: images/train
val: images/val

names:
  0: no_gear
  1: helmet_only
  2: vest_only
  3: helmet_and_vest
"""

with open(f"{SAVE_DIR}/data.yaml", "w") as f:
    f.write(yaml_content)

print("[DONE] Dataset created.")
