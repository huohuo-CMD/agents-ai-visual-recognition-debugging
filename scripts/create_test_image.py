#!/usr/bin/env python3
"""Create a test fire image for detection."""
import cv2
import numpy as np

def create_fire_test_image():
    height, width = 480, 640
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # 黑色背景
    img[:, :] = [0, 0, 0]

    # 绘制火焰形状
    colors = [
        (0, 50, 255),    # 红色外层
        (0, 80, 255),    # 橙色
        (0, 120, 255),   # 黄橙色
        (0, 180, 255),   # 黄色
        (0, 220, 255),   # 亮黄色
    ]

    for i, color in enumerate(colors):
        center_x = width // 2 + (i % 3 - 1) * 20
        center_y = height // 2 + 50 - i * 20
        radius = 60 - i * 8
        cv2.circle(img, (center_x, center_y), max(radius, 10), color, -1)

    # 添加火焰尖端
    cv2.circle(img, (width // 2, height // 2 - 50), 20, (0, 200, 255), -1)

    cv2.imwrite('test_fire_image.jpg', img)
    print("测试图片已创建: test_fire_image.jpg")

if __name__ == '__main__':
    create_fire_test_image()