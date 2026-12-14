# Fatigue Demo · 基于面部动作的实时疲劳驾驶检测

一个完全在本地运行的计算机视觉项目：结合 MediaPipe 人脸 / 手部关键点与 YOLO11s 目标检测，从眨眼、哈欠、视线、分心物品和手部动作五个维度实时评估驾驶员疲劳状态，并在画面上叠加综合评分与报警。

**项目展示页（GitHub Pages）：** <https://yyhyy123.github.io/fatigue_demo/>

## 功能特性

- **眨眼与闭眼监测**：基于 478 点人脸关键点计算 EAR，统计眨眼次数、闭眼持续时间与滚动 60 秒眨眼频率
- **哈欠检测**：基于 MAR，张嘴持续 ≥ 1.5 s 计为一次哈欠
- **视线估计**：利用虹膜关键点相对内外眼角的位置判断视线是否偏离前方
- **分心物品检测**：YOLO11s 检测手机 / 杯子 / 瓶子，每 3 帧推理一次并缓存结果
- **手部动作识别**：握持、举起、打电话、喝水四种动作（21 点手部骨架 + 几何与时间判定）
- **遮挡感知处理**：手或物品遮住眼、嘴时冻结眨眼 / 哈欠状态机并在遮挡结束后顺延计时
- **综合疲劳评分**：五维加权评分（0–1）与三级状态，评分 > 0.7 时显示 `DROWSY ALERT`
- **实时仪表盘**：叠加读数、人脸眼唇关键线、手部骨架、物品框与 FPS

## 快速开始

环境要求：Python 3.10 及以上（已在 3.13 上验证）、可用的摄像头（默认设备 0）。

```bash
git clone https://github.com/yyhyy/fatigue_demo.git
cd fatigue_demo
pip install -r requirements.txt
```

模型权重不随仓库提交（共约 30 MB），请下载后放到 `main.py` 同目录：

| 文件 | 用途 | 大小 | 下载 |
|---|---|---|---|
| `face_landmarker.task` | 人脸 478 点关键点 | 3.6 MB | [下载](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |
| `hand_landmarker.task` | 手部 21 点关键点 | 7.5 MB | [下载](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) |
| `yolo11s.pt` | 手机 / 杯子 / 瓶子检测 | 18.4 MB | [下载](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) |

然后运行：

```bash
python main.py
```

需要摄像头；按 `q` 或点击窗口关闭按钮退出。想排查手部关联问题，可运行 `python diagnose_hand.py`。

> 安装 `ultralytics` 时会自动安装 PyTorch，首次安装体积较大。推理全部在本地完成，无需联网或云端 API。

## 项目结构

```
fatigue_demo/
├── main.py              主程序：检测、跟踪、评分与可视化（约 1300 行）
├── diagnose_hand.py     手部关联诊断工具
├── requirements.txt     Python 依赖
├── docs/                GitHub Pages 项目展示页（index.html / styles.css / app.js）
└── 模型权重（需自行下载，放在根目录）
    ├── face_landmarker.task
    ├── hand_landmarker.task
    └── yolo11s.pt
```

## 技术栈

Python · OpenCV · MediaPipe Tasks（Face / Hand Landmarker）· Ultralytics YOLO11s · NumPy

## 疲劳评分模型

五个维度先换算为 0–1 的分项得分，再按权重加权求和（上限 1.0）：

| 维度 | 权重 | 分项得分规则 |
|---|---|---|
| 闭眼时长 | 0.35 | > 2.0 s → 1.0；> 1.0 s → 0.7；> 0.5 s → 0.4；否则 0 |
| 哈欠 | 0.25 | min(哈欠次数 ÷ 5, 1.0) |
| 眨眼频率 | 0.15 | < 10 或 > 30 次/分 → 0.8；< 13 或 > 25 次/分 → 0.4；否则 0 |
| 视线 | 0.15 | 偏离前方 → 1.0；居中 → 0 |
| 分心行为 | 0.10 | 手机靠近 → 1.0；杯 / 瓶靠近 → 0.7；否则 0 |

评分 > 0.65 为 `SEVERE FATIGUE`，> 0.35 为 `MILD FATIGUE`，否则 `NORMAL`；评分 > 0.70 时触发 `DROWSY ALERT` 报警。

## 说明

本项目仅供学习与研究用途，不能替代专业驾驶安全或医疗监测系统。
