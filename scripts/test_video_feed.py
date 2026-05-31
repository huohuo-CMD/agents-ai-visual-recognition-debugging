#!/usr/bin/env python3
"""Test video feed endpoint."""
import requests

response = requests.get('http://localhost:8000/video_feed', stream=True, timeout=5)
print(f'状态码: {response.status_code}')
print(f'Content-Type: {response.headers.get("Content-Type")}')

data = next(response.iter_content(chunk_size=1024), None)
if data:
    print(f'数据长度: {len(data)} bytes')
    print(f'前100字节: {data[:100]}')
else:
    print('没有收到数据')