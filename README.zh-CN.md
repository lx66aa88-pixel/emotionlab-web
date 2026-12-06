# EmotionLab

**完全在浏览器里运行的七类人脸表情识别。**
在 FER2013 上训练的三模型残差网络融合，导出成 ONNX，用一个纯静态网页运行：照片和摄像头画面都不会离开你的设备。

**[在线试用](https://lx66aa88-pixel.github.io/emotionlab-web/)** · [English](README.md)

![EmotionLab 网页的照片模式](docs/assets/photo-zh.webp)

- **留出测试集 FER2013 PrivateTest 准确率 73.9%**（2653/3589，Macro F1 73.9%），模型冻结后只评估了这一次；参与过选模的 PublicTest 上是 72.6%。模型是三个小图 ResNet18 加水平翻转测试时增强，基础 CNN 是 54.2%。
- **在浏览器本地运行**：YuNet 人脸检测和融合模型都在 Web Worker 里由 ONNX Runtime Web 执行，没有服务器，也不上传。
- **移植结果经过验证**：浏览器生成的 48×48 模型输入和原 Python 后端逐字节相同；ONNX 融合模型在全部 3589 张 PublicTest 图上与 PyTorch 预测完全一致。

## 快速开始

需要 Node.js 24（其他较新版本一般也可以）。ONNX 权重已经放在 `models/onnx/` 里，clone 下来就能直接运行：

```sh
cd web
npm install
npm run dev        # 打开 http://localhost:5173
```

`npm test` 会把浏览器版流水线和原后端的输出做对照；`npm run build` 会在 `web/dist/` 生成可以放到任何静态托管上的网站。在线试用的就是这个构建结果，每次推送到 `main` 时由 `.github/workflows/pages.yml` 自动部署到 GitHub Pages。

如果要从 PyTorch 权重重新导出（需要 Python 3.12，导出结果和仓库里的文件逐字节相同）：

```sh
pip install -r tools/requirements.txt
python tools/export_onnx.py --checkpoints /path/to/checkpoints
python tools/verify_onnx.py --checkpoints /path/to/checkpoints
```

## 结果

| 模型（FER2013 PublicTest，3589 张） | 答对 | 准确率 |
| --- | ---: | ---: |
| 基础 CNN | 1947 | 54.2% |
| ResNet18 · t3（宽度 16，Adam 微调） | 2453 | 68.3% |
| ResNet18 · w16（宽度 16，SGD，预热 + 余弦） | 2459 | 68.5% |
| ResNet18 · w32（宽度 32，SGD，预热 + 余弦） | 2511 | 70.0% |
| **融合：w32 + t3 + w16，各看原图和翻转图** | **2606** | **72.6%** |

单模型只统计原图。融合模型各类别 F1：快乐 0.89、惊喜 0.85、厌恶 0.77、愤怒 0.67、中立 0.65、悲伤 0.63、恐惧 0.59。错误主要集中在恐惧、悲伤、中立之间。

PublicTest 在训练过程中也用来挑选模型和轮次，所以这些数字偏乐观。留出的 PrivateTest 在融合模型冻结之后只评估了一次，从没用于选模（[评测记录](models/onnx/private_test.json)）：

| FER2013 PrivateTest，3589 张 | 答对 | 准确率 |
| --- | ---: | ---: |
| ResNet18 · t3，原图 + 翻转 | 2526 | 70.4% |
| ResNet18 · w16，原图 + 翻转 | 2545 | 70.9% |
| ResNet18 · w32，原图 + 翻转 | 2589 | 72.1% |
| **融合模型（网页里用的就是它）** | **2653** | **73.9%** |

PrivateTest 上 Macro F1 为 73.9%，各类别 F1：快乐 0.91、惊喜 0.84、厌恶 0.82、中立 0.72、愤怒 0.67、悲伤 0.62、恐惧 0.59。错误主要集中在悲伤、恐惧、中立之间：悲伤被判成中立 96 张，恐惧被判成悲伤 79 张，中立被判成悲伤 75 张。

![留出测试集上的混淆矩阵：每行是真实表情，格子是被判成各类的比例](docs/assets/confusion-matrix-zh.webp)

## 工作原理

```mermaid
flowchart LR
  A["照片或摄像头帧"] --> B["YuNet 在 960 / 320 两种尺寸检测<br/>合并 + 非极大值抑制"]
  B --> C["1.25 倍正方形裁剪<br/>边缘复制、转灰度<br/>Lanczos 缩到 48×48"]
  C --> D["w32 · t3 · w16<br/>原图 + 镜像"]
  D --> E["六组概率取平均<br/>→ 七类表情"]
```

| 模式 | 说明 |
| --- | --- |
| 照片 | 最多检测 32 张脸，显示每张脸的 48×48 模型输入和七类概率。 |
| 实时 | 摄像头画面按不超过 960 像素采样，跟踪一张脸（IoU ≥ 0.15，点击可切换），模糊或过暗时不出结果，概率做指数平滑（α = 0.45）。跟住一张脸后，下一帧只在它上一帧位置附近的小窗口里找（约 5 ms，原来全画面要 40 ms），每 0.5–2 秒再做一次全画面扫描；在 M1 Pro 的 Mac 上用 640×480 摄像头约 15 帧/秒（单线程 WASM）。网址后加 `?debug=1` 可以在自己的设备上看到每帧耗时（p50/p95，检测和分类分开计）。 |

![实时模式](docs/assets/live.webp)

## 验证

| 检查 | 结果 |
| --- | --- |
| ONNX 融合模型 vs PyTorch，FER2013 PublicTest | 都是 2606/3589；3589 张预测类别全部相同；概率最大差 7.3e-6 |
| ONNX vs PyTorch，4000 张合成输入 | 类别全部相同；最大差 1e-5（融合）、1e-4（logits） |
| 导出可复现 | `tools/export_onnx.py` 多次导出逐字节相同；导出前先按冻结清单核对权重 |
| 浏览器预处理 vs Pillow | Lanczos 缩放、RGB 转灰度逐字节相同 |
| 浏览器流水线 vs 原后端，4 张照片（0–4 张脸） | 人脸和顺序相同；检测框误差 ≤ 2e-5 像素；裁剪相同；48×48 输入相同；概率误差 ≤ 2e-7 |
| 在无界面 Chrome 里通过真实界面重复上述检查 | 页面显示的 48×48 输入与原后端相同 |

详见 [models/onnx/README.md](models/onnx/README.md) 和 [web/README.md](web/README.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `tools/export_onnx.py` | PyTorch 权重 → ONNX（三个单模型、融合模型、动态尺寸的 YuNet） |
| `tools/verify_onnx.py` | ONNX 与 PyTorch 的等价性检查、PublicTest 准确率、一次性的 PrivateTest 评测 |
| `models/onnx/` | ONNX 权重（融合模型、三个单模型、动态尺寸的 YuNet）、导出清单和验证记录 |
| `models/yunet/` | YuNet 2023mar 人脸检测器，MIT 许可 |
| `web/` | Vite + React + TypeScript 网页，Web Worker 推理，对照测试 |
| `docs/assets/` | README 用的截图 |

## 合理使用

模型输出的是图像中的表情类别，不能据此判断一个人的真实情绪或心理状态。FER2013 是规模小、标签有噪声、类别不均衡的 48×48 网络图片，在普通照片和摄像头画面上的准确率没有单独验证过，光线、角度、遮挡和人群差异都会影响结果。请不要用它评判、筛选或监控他人。

## 项目来历

模型训练于 2026 年秋季的大学课程项目 EmotionLab（[原始归档](https://github.com/lx66aa88-pixel/EmotionLab)）。这个仓库是课程项目结项后独立完成的开源重建，只包含推理部分：经过验证的 ONNX 导出、纯浏览器应用，以及把两者和原版联系起来的测试。

## 致谢与许可

代码以 [MIT 许可证](LICENSE) 发布。第三方组件保留各自的许可：YuNet（MIT，[models/yunet/LICENSE](models/yunet/LICENSE)），Archivo 和 IBM Plex Mono 字体（SIL OFL，`web/src/assets/fonts/`）。`models/onnx/` 里的 ONNX 权重供研究和教学使用；它们在 FER2013（ICML 2013 挑战赛）上训练，同样受该数据集条款约束，用于其他用途前请先确认这些条款。示例和测试照片来自 NASA（STS-135 机组合影；Eileen Collins 肖像，经 scikit-image 分发）。
