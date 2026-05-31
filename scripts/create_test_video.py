#!/usr/bin/env python3
"""Create a test video with fire-like colors for testing."""
import cv2
import numpy as np

def create_fire_test_video():
    width, height = 640, 480
    fps = 30
    out = cv2.VideoWriter('test_fire_video.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    for i in range(300):
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # 随机生成火焰状红色/橙色区域
        x = np.random.randint(100, 540)
        y = np.random.randint(100, 380)
        radius = np.random.randint(30, 80)

        overlay = frame.copy()
        cv2.circle(overlay, (x, y), radius, (0, 50, 255), -1)
        cv2.circle(overlay, (x, y), radius // 2, (0, 100, 255), -1)
        cv2.circle(overlay, (x, y), radius // 4, (0, 150, 255), -1)

        frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

        # 添加一些背景
        cv2.rectangle(frame, (0, 0), (width, height), (50, 50, 50), -1)

        out.write(frame)

    out.release()
    print("测试视频已创建: test_fire_video.mp4")
    print("您可以上传这个视频到系统进行测试")

if __name__ == '__main__':
    create_fire_test_video()