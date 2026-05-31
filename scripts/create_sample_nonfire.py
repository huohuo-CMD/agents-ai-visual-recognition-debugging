#!/usr/bin/env python3
"""Create sample non-fire images for training."""
import cv2
import numpy as np
import os

def create_nonfire_images(count=50):
    train_dir = 'data/train/non_fire'
    val_dir = 'data/val/non_fire'
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    train_count = int(count * 0.8)
    val_count = count - train_count
    
    for i in range(train_count):
        img = generate_nonfire_image()
        cv2.imwrite(f'{train_dir}/nonfire_train_{i:04d}.jpg', img)
    
    for i in range(val_count):
        img = generate_nonfire_image()
        cv2.imwrite(f'{val_dir}/nonfire_val_{i:04d}.jpg', img)
    
    print(f'Created {train_count} train non-fire images')
    print(f'Created {val_count} val non-fire images')

def generate_nonfire_image():
    np.random.seed(np.random.randint(0, 10000))
    
    patterns = [
        _create_sky(),
        _create_building(),
        _create_forest(),
        _create_room(),
        _create_road(),
    ]
    return patterns[np.random.randint(len(patterns))]

def _create_sky():
    h, w = 256, 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    gradient = np.linspace(135, 200, h)
    for i in range(h):
        img[i, :, :] = [gradient[i], gradient[i] + 30, 255]
    return img

def _create_building():
    h, w = 256, 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    gradient = np.linspace(180, 100, h)
    for i in range(h):
        img[i, :, :] = [gradient[i], gradient[i], gradient[i]]
    
    cv2.rectangle(img, (60, 100), (196, 256), (150, 150, 150), -1)
    
    for row in range(4):
        for col in range(5):
            x = 70 + col * 28
            y = 120 + row * 30
            cv2.rectangle(img, (x, y), (x + 20, y + 22), (200, 220, 240), -1)
    
    return img

def _create_forest():
    h, w = 256, 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(h):
        if i < h // 2:
            img[i, :, :] = [135, 206, 235]
        else:
            dark = int(34 + (i - h//2) / (h//2) * 20)
            img[i, :, :] = [dark, 139, dark]
    
    for _ in range(15):
        x = np.random.randint(20, w - 20)
        height = np.random.randint(60, 120)
        base = h - np.random.randint(20, 40)
        pts = np.array([[x, base], [x-15, base-height], [x+15, base-height]], np.int32)
        cv2.fillPoly(img, [pts], (34, 139, 34))
    
    return img

def _create_room():
    h, w = 256, 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, :] = [245, 245, 220]
    
    cv2.rectangle(img, (40, 180), (216, 256), (139, 119, 101), -1)
    
    cv2.rectangle(img, (60, 60), (120, 160), (200, 180, 160), -1)
    cv2.rectangle(img, (140, 60), (200, 160), (200, 180, 160), -1)
    
    cv2.circle(img, (128, 40), 30, (255, 255, 200), -1)
    
    return img

def _create_road():
    h, w = 256, 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(h):
        if i < h // 3:
            img[i, :, :] = [135, 206, 235]
        elif i < h * 2 // 3:
            img[i, :, :] = [34, 139, 34]
        else:
            img[i, :, :] = [100, 100, 100]
    
    cv2.line(img, (128, h//3), (128, h), (255, 255, 255), 3)
    
    return img

if __name__ == '__main__':
    create_nonfire_images(count=60)