#!/usr/bin/env python3
"""Download FireNET dataset from GitHub."""
import requests
import os

def download_firenet():
    url = 'https://github.com/OlafenwaMoses/FireNET/archive/refs/heads/master.zip'
    print('正在下载 FireNET 数据集...')
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open('FireNET-master.zip', 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        size = os.path.getsize('FireNET-master.zip') / 1024 / 1024
        print(f'下载完成! 文件大小: {size:.2f} MB')
        return True
    except Exception as e:
        print(f'下载失败: {e}')
        return False

if __name__ == '__main__':
    download_firenet()