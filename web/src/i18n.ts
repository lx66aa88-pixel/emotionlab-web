export type Lang = 'zh' | 'en';

export const EMOTIONS = {
  en: ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'],
  zh: ['愤怒', '厌恶', '恐惧', '快乐', '悲伤', '惊喜', '中立'],
} as const;

const zh = {
  title: 'EmotionLab',
  tagline: '七类人脸表情识别，完全在浏览器里运行',
  intro:
    '照片和摄像头画面只在这台设备上处理，不会上传。检测、裁剪和推理沿用原 Python 后端的算法，测试中逐像素一致，模型是三个残差网络加翻转视图的融合。',
  badges: ['留出测试集准确率 73.9%', '图像不离开设备', 'ONNX Runtime Web'],
  tabs: { photo: '照片', live: '实时' },
  engine: {
    loading: '正在加载模型',
    starting: '正在启动推理引擎…',
    ready: (ms: number) => `模型就绪 · ${(ms / 1000).toFixed(1)} 秒`,
    failed: '模型加载失败',
  },
  photo: {
    dropTitle: '拖入照片，或点击选择',
    dropTitleTouch: '点击选择照片',
    dropHint: 'JPEG、PNG、WebP，不超过 2500 万像素',
    sample: '用示例照片试试',
    sampleCredit: '示例照片：NASA STS-135 机组合影',
    another: '换一张',
    analyzing: '正在分析…',
    noFace: '没有检测到人脸。请换一张光线清晰、正面无遮挡的照片。',
    tooMany: '检测到超过 32 张人脸，请先裁出需要的区域再试。',
    tooLarge: '照片超过 2500 万像素，请先缩小再试。',
    decodeFailed: '这个文件无法在当前浏览器打开。HEIC 照片请先导出为 JPEG。',
    faces: (n: number) => `检测到 ${n} 张人脸`,
    face: (id: number) => `人脸 ${id}`,
    timing: (decode: number, detect: number, classify: number) =>
      `解码 ${decode.toFixed(0)} ms · 检测 ${detect.toFixed(0)} ms · 分类 ${classify.toFixed(0)} ms`,
  },
  live: {
    start: '开启摄像头',
    stop: '关闭摄像头',
    hint: '画面只在本机分析，不录制也不上传。点击画面里的人脸可以切换观测对象。',
    off: '摄像头未开启',
    opening: '等待摄像头授权…',
    status: {
      ok: '正在观测',
      no_face: '没有检测到人脸',
      target_lost: '目标暂时离开画面，点击人脸重新选择',
      low_quality: '画面模糊或光线不足，请保持清晰、正面',
      too_many: '画面里的人脸太多',
    },
    smoothed: '平滑后',
    raw: '当前帧',
    rate: (fps: number, ms: number) => `${fps.toFixed(1)} 帧/秒 · 单帧 ${ms.toFixed(0)} ms`,
    errors: {
      NotAllowedError: '摄像头权限被拒绝。请在浏览器和系统隐私设置里允许此页面使用摄像头。',
      NotFoundError: '没有找到可用的摄像头。',
      NotReadableError: '摄像头无法读取，可能正被其他程序占用。',
      OverconstrainedError: '当前摄像头不支持请求的格式。',
      SecurityError: '浏览器禁止访问摄像头。请通过 https 或 localhost 打开本页。',
      default: '摄像头无法打开，请检查设备和浏览器权限。',
    } as Record<string, string>,
  },
  result: { input: '模型输入 48×48', detection: '检测置信度', top: '最可能的表情' },
  modelCard: {
    title: '模型卡',
    heldOutTitle: '留出测试集 FER2013 PrivateTest（3589 张）',
    heldOutNote: (correct: number, total: number, f1: number) =>
      `${correct}/${total}，Macro F1 ${(f1 * 100).toFixed(1)}%。模型冻结后只评估过这一次，从没用于选模。`,
    ladderTitle: 'FER2013 PublicTest（参与选模，3589 张）',
    models: {
      baseline: '基础 CNN',
      t3: 'ResNet18 · t3',
      w16: 'ResNet18 · w16',
      w32: 'ResNet18 · w32',
      ensemble: '三模型 + 翻转',
    } as Record<string, string>,
    ladderNote: '单模型为只看原图的结果。PublicTest 用来挑选模型和轮次，所以数字偏乐观。本页运行的 ONNX 模型在两个测试集上分别复现了 2606 和 2653 张。',
    classTitle: '各类别 F1（融合模型，留出测试集）',
    support: (n: number) => `${n} 张`,
    classNote: '厌恶只有 55 张测试图，分数波动较大。',
    matrixTitle: '混淆矩阵（留出测试集）',
    matrixTrue: '真实',
    matrixPredicted: '预测',
    short: ['愤怒', '厌恶', '恐惧', '快乐', '悲伤', '惊喜', '中立'],
    cell: (truth: string, predicted: string, count: number, share: number) =>
      `真实为${truth}、预测为${predicted}：${count} 张（占该行 ${(share * 100).toFixed(1)}%）`,
    matrixNote:
      '每行是一种真实表情，格子里是它被判成各类的比例，小字是张数；对角线是判对的。混淆最多的是悲伤、恐惧和中立：悲伤被判成中立 96 张，恐惧被判成悲伤 79 张，中立被判成悲伤 75 张。',
    limitsTitle: '局限',
    limits: [
      'PublicTest 在训练过程中也用来挑选模型和轮次，72.6% 偏乐观；模型冻结后在留出的 PrivateTest 上只评估过一次，准确率 73.9%（2653/3589），Macro F1 73.9%。',
      'FER2013 是 48×48 的网络灰度图，标签有噪声，各类别样本很不均衡。',
      '在普通照片和摄像头画面上的准确率没有单独验证过，光线、角度、遮挡和人群差异都会影响结果。',
      '表情类别不等于真实情绪，请不要用于评判、筛选或监控他人。',
    ],
  },
  how: {
    title: '工作原理',
    steps: [
      ['人脸检测', 'YuNet 在长边 960 和 320 两种尺寸下检测，合并后做非极大值抑制。'],
      ['裁剪', '以检测框长边的 1.25 倍取正方形，越界部分复制边缘，转灰度后用 Lanczos 缩到 48×48。'],
      ['三模型融合', '三个小图 ResNet18（宽度 32、16，以及较早训练的另一个宽度 16 模型），各看原图和水平翻转图。'],
      ['输出', '六组概率取平均，得到七类表情的概率。'],
    ],
  },
  disclaimer: '模型输出的是图像中的表情类别，不能据此判断一个人的真实情绪或心理状态。',
  credits:
    '模型在 FER2013 上训练；人脸检测器 YuNet（MIT，OpenCV Zoo）；字体 Archivo、IBM Plex Mono（SIL OFL）。',
};

const en: typeof zh = {
  title: 'EmotionLab',
  tagline: 'Seven-class facial expression recognition that runs entirely in your browser',
  intro:
    'Photos and camera frames are processed on this device and never uploaded. Detection, cropping and inference follow the original Python backend and match it pixel for pixel in tests; the classifier is a three-model residual ensemble with flip test-time augmentation.',
  badges: ['73.9% held-out test accuracy', 'Images stay on device', 'ONNX Runtime Web'],
  tabs: { photo: 'Photo', live: 'Live' },
  engine: {
    loading: 'Loading models',
    starting: 'Starting the inference engine…',
    ready: (ms: number) => `Models ready · ${(ms / 1000).toFixed(1)} s`,
    failed: 'Could not load models',
  },
  photo: {
    dropTitle: 'Drop a photo here, or click to choose',
    dropTitleTouch: 'Tap to choose a photo',
    dropHint: 'JPEG, PNG or WebP, up to 25 megapixels',
    sample: 'Try a sample photo',
    sampleCredit: 'Sample: NASA STS-135 crew portrait',
    another: 'Choose another',
    analyzing: 'Analyzing…',
    noFace: 'No face found. Try a clear, well-lit, frontal photo.',
    tooMany: 'More than 32 faces found. Crop the area you need and try again.',
    tooLarge: 'The photo is larger than 25 megapixels. Please downscale it first.',
    decodeFailed: 'This browser cannot open the file. Export HEIC photos as JPEG first.',
    faces: (n: number) => `${n} face${n === 1 ? '' : 's'} found`,
    face: (id: number) => `Face ${id}`,
    timing: (decode: number, detect: number, classify: number) =>
      `decode ${decode.toFixed(0)} ms · detect ${detect.toFixed(0)} ms · classify ${classify.toFixed(0)} ms`,
  },
  live: {
    start: 'Start camera',
    stop: 'Stop camera',
    hint: 'Frames are analyzed locally, never recorded or uploaded. Click a face to follow it.',
    off: 'Camera is off',
    opening: 'Waiting for camera permission…',
    status: {
      ok: 'Observing',
      no_face: 'No face found',
      target_lost: 'Target left the frame. Click a face to choose again',
      low_quality: 'Blurry or too dark. Keep your face clear and frontal',
      too_many: 'Too many faces in view',
    },
    smoothed: 'smoothed',
    raw: 'this frame',
    rate: (fps: number, ms: number) => `${fps.toFixed(1)} fps · ${ms.toFixed(0)} ms per frame`,
    errors: {
      NotAllowedError: 'Camera permission was denied. Allow camera access for this page in the browser and system settings.',
      NotFoundError: 'No camera was found.',
      NotReadableError: 'The camera cannot be read; another app may be using it.',
      OverconstrainedError: 'The camera does not support the requested format.',
      SecurityError: 'The browser blocks camera access. Open this page over https or on localhost.',
      default: 'The camera could not be opened. Check the device and browser permissions.',
    },
  },
  result: { input: 'Model input 48×48', detection: 'Detection score', top: 'Most likely expression' },
  modelCard: {
    title: 'Model card',
    heldOutTitle: 'Held-out FER2013 PrivateTest (3,589 images)',
    heldOutNote: (correct: number, total: number, f1: number) =>
      `${correct}/${total}, macro F1 ${(f1 * 100).toFixed(1)}%. Evaluated once, after the model was frozen; never used for selection.`,
    ladderTitle: 'FER2013 PublicTest (used for model selection, 3,589 images)',
    models: {
      baseline: 'Basic CNN',
      t3: 'ResNet18 · t3',
      w16: 'ResNet18 · w16',
      w32: 'ResNet18 · w32',
      ensemble: 'Ensemble + flip',
    },
    ladderNote: 'Single models are shown on the raw image only. PublicTest was used to pick models and epochs, so these numbers are optimistic. The ONNX model on this page reproduces 2606 and 2653 correct on the two splits.',
    classTitle: 'Per-class F1 (ensemble, held-out test)',
    support: (n: number) => `${n} images`,
    classNote: 'Disgust has only 55 test images, so its score is noisy.',
    matrixTitle: 'Confusion matrix (held-out test)',
    matrixTrue: 'True',
    matrixPredicted: 'Predicted',
    short: ['Ang', 'Dis', 'Fea', 'Hap', 'Sad', 'Sur', 'Neu'],
    cell: (truth: string, predicted: string, count: number, share: number) =>
      `True ${truth}, predicted ${predicted}: ${count} images (${(share * 100).toFixed(1)}% of the row)`,
    matrixNote:
      'Each row is one true expression; cells show the share predicted as each class, with the image count below. The diagonal is correct. Sad, Fear and Neutral are confused most: Sad taken for Neutral 96 times, Fear for Sad 79, Neutral for Sad 75.',
    limitsTitle: 'Limitations',
    limits: [
      'PublicTest was also used to pick models and epochs, so 72.6% is optimistic. The held-out PrivateTest was evaluated once, after the model was frozen: 73.9% (2653/3589), macro F1 73.9%.',
      'FER2013 consists of 48×48 grayscale web images with noisy labels and strongly imbalanced classes.',
      'Accuracy on everyday photos and webcam frames has not been validated; lighting, pose, occlusion and demographics all affect results.',
      'An expression category is not an emotion. Do not use this to judge, screen or monitor people.',
    ],
  },
  how: {
    title: 'How it works',
    steps: [
      ['Detect', 'YuNet runs at 960 px and 320 px long edges; boxes are merged with non-maximum suppression.'],
      ['Crop', 'A square 1.25× the longer box side, edge-replicated outside the image, grayscale, Lanczos to 48×48.'],
      ['Ensemble', 'Three small-image ResNet18s (widths 32 and 16, plus an earlier width-16 run), each on the image and its mirror.'],
      ['Output', 'The six probability vectors are averaged into seven expression classes.'],
    ],
  },
  disclaimer:
    'The model reports the facial expression category in an image. It cannot tell what a person actually feels or their mental state.',
  credits:
    'Trained on FER2013. Face detector: YuNet (MIT, OpenCV Zoo). Fonts: Archivo and IBM Plex Mono (SIL OFL).',
};

export const STRINGS = { zh, en };
export type Strings = typeof zh;

export function initialLang(): Lang {
  const saved = localStorage.getItem('emotionlab-lang');
  if (saved === 'zh' || saved === 'en') return saved;
  return navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en';
}
