# AI 火灾检测系统 v2

> 基于深度学习和计算机视觉的机房火灾风险识别系统

## 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              前端界面 (HTML/JS)                          │
│                    实时监控 · 图片检测 · 历史记录 · 统计报表              │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↑↓ WebSocket / HTTP
┌─────────────────────────────────────────────────────────────────────────┐
│                            FastAPI 后端服务                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ 视频流接口    │  │ 检测API      │  │ WebSocket    │  │ 历史记录API  │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↑↓
┌─────────────────────────────────────────────────────────────────────────┐
│                         火灾检测引擎 (Hybrid)                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Deep Learning (ResNet18)  →  火灾概率 (0-1)                    │   │
│  │  + Traditional CV (HSV+YCbCr) → 空间验证                        │   │
│  │  + Temporal Smoothing → 时序一致性过滤                          │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↑↓
┌─────────────────────────────────────────────────────────────────────────┐
│                         数据层                                          │
│              SQLite (检测记录) · 文件系统 (训练图片/模型)                 │
└─────────────────────────────────────────────────────────────────────────┘
```

## 核心改进

### 1. 模型真正被加载使用
- **v1 问题**: `fire_detector_enhanced.py` 的 `load_model()` 是空函数，模型文件躺在磁盘上但代码不加载它
- **v2 解决**: `backend/core/fire_detector.py` 真正实现 `torch.load()`，模型权重被正确加载到 GPU/CPU 进行推理

### 2. 训练数据使用真实图片
- **v1 问题**: `create_sample_data.py` 用 OpenCV 画红色圆形作为"火灾"，完全无意义
- **v2 解决**: `scripts/prepare_firenet.py` 处理真实的 FireNET 数据集，包含真实火灾场景照片

### 3. 迁移学习而非从头训练
- **v1 问题**: 自定义 4 层 CNN 从头训练，参数量小、收敛慢、效果差
- **v2 解决**: 基于 ResNet18 (ImageNet 预训练) 微调，冻结前层 + 渐进解冻策略

### 4. 现代 Web 技术栈
- **v1**: Flask + HTTP 轮询 (每秒请求一次)
- **v2**: FastAPI + WebSocket 实时推送 + MJPEG 视频流

### 5. 数据持久化
- **v1**: 历史记录仅存内存 (100条上限)，重启丢失
- **v2**: SQLite 持久化存储，支持查询、统计、导出

## 快速开始

### 环境准备

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 准备数据

```bash
# 下载 FireNET 数据集并放置到项目根目录
# https://github.com/OlafenwaMoses/FireNET

# 解压并划分训练/验证集
python scripts/prepare_firenet.py --zip FireNET-master.zip --out data/
```

### 训练模型

```bash
# 训练 ResNet18 火灾检测模型
python scripts/train.py \
    --data-dir data \
    --backbone resnet18 \
    --epochs 30 \
    --batch-size 32 \
    --lr 1e-4

# 模型保存到: models/fire_resnet18_best.pth
```

### 启动服务

```bash
# 一键启动
python scripts/run.py

# 或手动启动
python backend/app/main.py

# 访问: http://localhost:8000
```

## 项目结构

```
ai_fire_detection_refactored/
├── backend/                    # FastAPI 后端
│   ├── app/
│   │   └── main.py            # 主服务入口 (含 WebSocket)
│   ├── core/
│   │   ├── config.py          # 配置管理
│   │   ├── fire_detector.py   # 混合检测引擎 (DL + CV)
│   │   └── schemas.py         # Pydantic 数据模型
│   ├── models/
│   │   └── database.py        # SQLAlchemy 数据库模型
│   ├── static/
│   │   ├── style.css          # 暗色主题样式
│   │   └── app.js             # 前端交互逻辑
│   └── templates/
│       └── index.html         # 单页应用模板
├── frontend/                   # 前端资源 (开发用)
│   └── css/style.css
├── scripts/                    # 工具脚本
│   ├── prepare_firenet.py     # 数据集准备
│   ├── train.py               # 模型训练
│   └── run.py                 # 一键启动
├── data/                       # 数据集目录
│   ├── train/fire/            # 火灾训练图片
│   ├── train/non_fire/        # 非火灾训练图片
│   ├── val/fire/              # 火灾验证图片
│   └── val/non_fire/          # 非火灾验证图片
├── models/                     # 模型文件
│   └── fire_resnet18_best.pth # 训练好的模型
├── logs/                       # 日志和数据库
│   └── detections.db          # SQLite 检测记录
├── requirements.txt            # Python 依赖
└── README.md                   # 本文件
```

## 检测引擎详解

### 混合检测策略

```python
# 1. 深度学习推理 (ResNet18)
dl_confidence = model(frame)  # 输出 0-1 的火灾概率

# 2. 传统 CV 验证 (颜色空间 + 形态学)
spatial_confidence, contours = traditional_detect(frame)

# 3. 时序平滑 (降低单帧误报)
final_detection = temporal_smooth(dl_confidence, spatial_confidence)
```

### 报警等级

| 等级 | 置信度阈值 | 颜色 | 说明 |
|------|-----------|------|------|
| safe | 0-50% | 🟢 绿色 | 安全状态 |
| warning | 50-70% | 🟡 橙色 | 预警，需关注 |
| alert | 70-85% | 🔴 红色 | 警戒，确认火情 |
| critical | 85%+ | 🔴 红色闪烁 | 紧急，立即响应 |

### 时序一致性

系统维护一个滑动窗口 (默认 8 帧)，只有当窗口内 ≥60% 的帧都判定为火灾时，才会触发报警。这有效过滤了单帧误报。

## API 接口

### HTTP 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/health` | GET | 健康检查，返回模型加载状态 |
| `/api/cameras` | GET | 列出可用摄像头 |
| `/api/cameras/{id}/switch` | POST | 切换摄像头 |
| `/api/stats` | GET | 获取统计数据 |
| `/api/history` | GET | 获取历史记录 (支持 has_fire 过滤) |
| `/api/detect-image` | POST | 上传图片进行检测 |
| `/video_feed` | GET | MJPEG 视频流 |

### WebSocket 接口

连接: `ws://localhost:8000/ws`

```javascript
// 发送心跳
ws.send(JSON.stringify({ action: "ping" }))

// 请求当前状态
ws.send(JSON.stringify({ action: "get_status" }))

// 接收实时状态推送
ws.onmessage = (event) => {
    const msg = JSON.parse(event.data)
    // msg.type === "status"
    // msg.data = { has_fire, confidence, alarm_level, ... }
}
```

## 训练细节

### 数据增强策略

```python
transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

### 训练策略

1. **阶段 1 (Epoch 0-10)**: 冻结 ResNet 骨干网络，只训练分类头
2. **阶段 2 (Epoch 10+)**: 解冻骨干网络，使用更低学习率 (1e-5) 微调
3. **类别平衡**: 使用 `WeightedRandomSampler` 处理火灾/非火灾样本不平衡
4. **早停机制**: 验证准确率 5 轮不提升则降低学习率

### 损失函数

- `CrossEntropyLoss` with label smoothing (0.1)
- 防止模型过度自信，提升泛化能力

## 常见问题

### Q: 模型加载失败怎么办？

A: 检查 `models/fire_resnet18_best.pth` 是否存在。如果不存在，系统会回退到传统 CV 检测模式（仅颜色阈值，准确率较低）。

### Q: 如何添加自己的训练数据？

A: 将图片放入对应目录：
- 火灾图片: `data/train/fire/`
- 非火灾图片: `data/train/non_fire/`
然后重新运行训练脚本。

### Q: 支持多摄像头吗？

A: 支持。系统会自动检测可用摄像头，前端界面提供下拉选择框切换。

### Q: 如何部署到生产环境？

A: 建议使用 Docker + Gunicorn + Nginx：

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "backend.app.main:app"]
```

## 技术栈

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch 2.0+ |
| 计算机视觉 | OpenCV 4.8+ |
| 后端框架 | FastAPI 0.104+ |
| 数据库 | SQLite (SQLAlchemy) |
| 实时通信 | WebSocket |
| 视频流 | MJPEG over HTTP |
| 前端 | 原生 HTML5 / CSS3 / ES6+ |

## 许可证

MIT License

## 致谢

- FireNET Dataset: https://github.com/OlafenwaMoses/FireNET
- PyTorch Team: https://pytorch.org/
- FastAPI: https://fastapi.tiangolo.com/
