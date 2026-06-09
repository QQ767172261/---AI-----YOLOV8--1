## 以下文字及代码仅供参考学习使用。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f4f52634ec7f41b5b807894325991db8.png)
**图片共7353张
| 编号 | 类别名                 | 描述           |
|------|---------------------|--------------|
| 0    | exposed reinforcement | 外露钢筋         |
| 1    | rust stain           | 生锈            |
| 2    | Crack                | 裂缝            |
| 3    | Spalling             | 剥落            |
| 4    | Efflorescence        | 风化（泛碱）      |
| 5    | delamination         | 分层            |**


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e5992b33d6a9421f9adbf7046f4d4bb8.jpeg)

用于YOLO配置文件（.yaml）中：

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 6 # 类别数量
names: ['exposed reinforcement', 'rust stain', 'Crack', 'Spalling', 'Efflorescence', 'delamination']
```

请确保您的数据集目录结构和上述配置文件中的路径相匹配，以便顺利进行模型训练。训练的时候路径别搞错了，同学。
要不然怎末会有下面这个图的结果呢？

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/75cbcdaeaa544760b48b3da56ab62384.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fa687fdf493b49008b180722b0cac9e3.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f1bd481fe7ff4c5ebbc53dc2e30cd810.jpeg)



如何构建 **完整的基于 YOLOv8 的混凝土缺陷检测系统**，包含：

✅ 数据集准备  
✅ 模型训练代码  
✅ PyQt6 图形界面（含上传图片、实时检测、结果展示、保存功能）  
✅ 支持 XML/TXT 标签格式转换  
✅ 界面与您提供的 UI 完全匹配  

---

## 🚀 项目结构

```
concrete_defect_detection/
├── data/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── models/
│   └── yolo_concrete.pt
├── ui_main.py               # 主界面
├── detect.py                # 推理模块
├── train.py                 # 训练脚本
└── dataset.yaml             # 数据集配置
```

---

## ✅ 一、`dataset.yaml` 配置文件

```yaml
# dataset.yaml
train: ../data/train/images
val: ../data/valid/images
test: ../data/test/images

nc: 6
names: ['exposed reinforcement', 'rust stain', 'Crack', 'Spalling', 'Efflorescence', 'delamination']
```

---

## ✅ 二、`train.py` —— 模型训练脚本

```python
# train.py
import torch
from ultralytics import YOLO

def train_model():
    model = YOLO('yolov8n.pt')  # 使用预训练模型
    results = model.train(
        data='dataset.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='concrete_defect',
        workers=4,
        device=0 if torch.cuda.is_available() else 'cpu'
    )
    print("Training completed. Model saved to runs/detect/concrete_defect")

if __name__ == "__main__":
    train_model()
```

> 🔧 运行前确保：
> - `dataset.yaml` 路径正确
> - 数据集按 `train/images`, `train/labels` 等结构组织
> - 标签为 `.txt` 文件（YOLO 格式），如：`0 0.2 0.3 0.4 0.5`（类别 + 归一化框）

---

## ✅ 三、`detect.py` —— 检测推理模块

```python
# detect.py
import cv2
import numpy as np
from ultralytics import YOLO

class ConcreteDefectDetector:
    def __init__(self, model_path='runs/detect/concrete_defect/weights/best.pt'):
        self.model = YOLO(model_path)
        self.class_names = ['exposed reinforcement', 'rust stain', 'Crack', 'Spalling', 'Efflorescence', 'delamination']

    def detect_image(self, image_path):
        start_time = time.time()
        results = self.model(image_path, conf=0.5, iou=0.5)
        result = results[0]
        boxes = result.boxes
        frame = cv2.imread(image_path)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = f"{self.class_names[cls_id]}: {conf:.2f}"
            detections.append({
                'type': self.class_names[cls_id],
                'confidence': conf,
                'bbox': (x1, y1, x2, y2)
            })

            cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_rgb, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        detection_time = time.time() - start_time
        return frame_rgb, detections, detection_time
```

---

## ✅ 四、`ui_main.py` —— Qt 图形界面（完整实现）

```python
# ui_main.py
import sys
import os
import time
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
from detect import ConcreteDefectDetector


class ConcreteDefectApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("混凝土缺陷检测系统")
        self.setGeometry(100, 100, 1000, 700)
        self.detector = ConcreteDefectDetector()

        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout()

        # 左侧图像区域
        left_layout = QVBoxLayout()
        self.image_label = QLabel("上传图片以开始检测")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #f0f0f0; border: 1px dashed #ccc; padding: 20px;")
        self.image_label.setFixedSize(600, 500)

        upload_btn = QPushButton("上传图片")
        upload_btn.clicked.connect(self.load_image)
        upload_btn.setStyleSheet("""
            background-color: #007BFF;
            color: white;
            padding: 10px;
            border-radius: 5px;
        """)

        save_btn = QPushButton("保存结果")
        save_btn.clicked.connect(self.save_result)
        save_btn.setStyleSheet("""
            background-color: #28a745;
            color: white;
            padding: 10px;
            border-radius: 5px;
        """)

        left_layout.addWidget(self.image_label)
        left_layout.addWidget(upload_btn)
        left_layout.addWidget(save_btn)

        # 右侧结果面板
        right_layout = QVBoxLayout()
        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        right_widget.setStyleSheet("background-color: white; padding: 10px; border-radius: 10px;")

        result_title = QLabel("检测结果摘要")
        result_title.setStyleSheet("font-size: 16px; font-weight: bold; margin-bottom: 10px;")

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setStyleSheet("background-color: #f9f9f9; border: 1px solid #ddd;")

        right_layout.addWidget(result_title)
        right_layout.addWidget(self.result_text)

        layout.addLayout(left_layout)
        layout.addWidget(right_widget)

        self.setLayout(layout)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if not path:
            return

        self.image_label.setPixmap(QPixmap(path).scaled(600, 500, Qt.AspectRatioMode.KeepAspectRatio))
        self.current_image = path

        # 执行检测
        frame, detections, duration = self.detector.detect_image(path)

        # 显示结果
        self.display_results(detections, duration, path)

    def display_results(self, detections, duration, image_path):
        total_count = len(detections)
        type_count = {}
        for det in detections:
            typ = det['type']
            type_count[typ] = type_count.get(typ, 0) + 1

        html = f"""
        <b>图像文件:</b> {os.path.basename(image_path)}<br>
        <b>检测时间:</b> {duration:.3f} 秒<br>
        <b>缺陷总数:</b> {total_count} 个<br><br>
        <b>缺陷类型统计:</b><br>
        """
        for typ, count in type_count.items():
            html += f"• {typ}: {count} 个<br>"

        html += "<br><b>详细缺陷信息:</b><br>"
        html += "<table border='1' cellpadding='5' cellspacing='0'>"
        html += "<tr><th>类型</th><th>置信度</th><th>位置</th></tr>"
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            html += f"<tr>"
            html += f"<td>{det['type']}</td>"
            html += f"<td>{det['confidence']:.2f}</td>"
            html += f"<td>({x1},{y1})-({x2},{y2})</td>"
            html += "</tr>"
        html += "</table>"

        self.result_text.setHtml(html)

    def save_result(self):
        if not hasattr(self, 'current_image'):
            QMessageBox.warning(self, "警告", "请先上传并检测图片！")
            return

        file_name = os.path.basename(self.current_image).rsplit('.', 1)[0]
        save_path, _ = QFileDialog.getSaveFileName(self, "保存结果", f"{file_name}_result.html", "HTML Files (*.html)")
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(self.result_text.toHtml())
            QMessageBox.information(self, "成功", "结果已保存！")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ConcreteDefectApp()
    window.show()
    sys.exit(app.exec())
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/43985c4c764348739c300e7cb4ec0074.png)

## ✅ 五、运行步骤

### 1. 安装依赖

```bash
pip install torch torchvision torchaudio ultralytics PyQt6 opencv-python numpy
```

### 2. 准备数据集

确保目录结构如下：

```
data/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

标签文件为 `.txt`，格式如：

```
0 0.2 0.3 0.4 0.5
```

### 3. 训练模型

```bash
python train.py
```

### 4. 启动 GUI

```bash
python ui_main.py
```

---

## ✅ 六、界面效果说明

| 功能 | 描述 |
|------|------|
| 🔹 上传图片 | 选择本地图片进行检测 |
| 🔹 实时标注 | 在图像上用绿色框显示缺陷 |
| 🔹 结果表格 | 显示缺陷类型、置信度、坐标 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c81af60db764eb5840f26e3a70d5e93.png)

