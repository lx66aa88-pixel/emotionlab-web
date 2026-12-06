#!/usr/bin/env python3
"""Export the frozen EmotionLab three-model ensemble to ONNX.

    python tools/export_onnx.py --checkpoints /path/to/EmotionLab/checkpoints

Writes to --out (default: models/onnx):
  w32.onnx, t3.onnx, w16.onnx    single models, input image [N,1,48,48] -> logits [N,7]
  emotionlab_ensemble.onnx       all three models on the raw and the horizontally
                                 flipped image; the six softmax outputs are averaged
                                 with equal weight -> probabilities [N,7]
  yunet_2023mar_dynamic.onnx     the YuNet face detector (models/yunet, MIT) with its
                                 fixed 640x640 input relaxed to any H x W, so the
                                 browser can run it at the same sizes OpenCV does
  manifest.json                  SHA-256 digests, sources and the I/O contract

Each checkpoint is checked against the frozen T3.8 manifest of the original
project (file SHA-256, format, epoch, labels, preprocessing, parameter count and
a digest of every tensor) before export, so the architecture below is proven to
be the one that produced the recorded 2606/3589 PublicTest result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral')
LABELS_ZH = ('愤怒', '厌恶', '恐惧', '快乐', '悲伤', '惊喜', '中立')
PREPROCESSING = 'float32 / 255; [N,1,48,48]'
OPSET = 17

# Values from configs/inference/best_triple.json (frozen T3.8 ensemble). Order matters:
# it is the order of the original fusion code.
MODELS = (
    {'key': 'w32', 'checkpoint': 't37_w32_s101/best.pt', 'format_version': 37, 'width': 32,
     'epoch': 93, 'parameters': 2796263,
     'sha256': '712b65af54576eb1ad97d502500183eec1d172039d707b01d6ac974c4e3a061f',
     'state_sha256': '8729863873c3d6dced9d313bca329e3c4ce19f68ccced3df0b987f4703002a91'},
    {'key': 't3', 'checkpoint': 't3_06_unweighted_s42/best.pt', 'format_version': 3, 'width': 16,
     'epoch': 56, 'parameters': 700791,
     'sha256': '4d7103ea4cb39b69ae5358f9767befb4a581d472da7bd348c2715a12a82925f8',
     'state_sha256': '33efbc37a1ed602cf9ff868beffeefc7c88495cb38c74c1c456ff477ab148874'},
    {'key': 'w16', 'checkpoint': 't37_w16_s101/best.pt', 'format_version': 37, 'width': 16,
     'epoch': 97, 'parameters': 700791,
     'sha256': 'f4f4eb804aa5d012d5ad14c52dd5060bb5ca7438c88ac42259442b1c1dc70cfd',
     'state_sha256': 'caf48f72a7ccff19592f385b0114e0b844cb07a3f6466dc51c36d01e9f4a107a'},
)


YUNET = ROOT / 'models/yunet/face_detection_yunet_2023mar.onnx'
YUNET_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
YUNET_OUT = 'yunet_2023mar_dynamic.onnx'


def export_yunet(source, path):
    """Copy YuNet with symbolic input H/W. Its Reshape targets are [1,-1,C] and its
    Resize nodes use scale factors, so no weight or node changes are needed; the
    input must be zero-padded to multiples of 32, as OpenCV's FaceDetectorYN does."""
    import onnx
    if file_sha256(source) != YUNET_SHA256:
        raise ValueError('YuNet SHA-256 differs from the pinned 2023mar release: %s' % source)
    model = onnx.load(str(source))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for dim, name in ((dims[2], 'height'), (dims[3], 'width')):
        dim.ClearField('dim_value')
        dim.dim_param = name
    for output in model.graph.output:
        cells = output.type.tensor_type.shape.dim[1]
        cells.ClearField('dim_value')
        cells.dim_param = 'cells_' + output.name.split('_')[1]
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))


class ResidualBlock(nn.Module):
    """Two 3x3 conv + BN, with a 1x1 projection shortcut when the shape changes."""

    def __init__(self, source, target, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(source, target, 3, stride, 1, bias=False),
            nn.BatchNorm2d(target),
            nn.ReLU(),
            nn.Conv2d(target, target, 3, 1, 1, bias=False),
            nn.BatchNorm2d(target),
        )
        self.shortcut = (
            nn.Identity()
            if source == target and stride == 1
            else nn.Sequential(nn.Conv2d(source, target, 1, stride, bias=False),
                               nn.BatchNorm2d(target))
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.branch(x) + self.shortcut(x))


class SmallResNet18(nn.Module):
    """18-layer residual CNN for 48x48 grayscale faces: 3x3 stem, no max-pool,
    four stages of two blocks, widths w/2w/4w/8w, spatial 48/24/12/6.

    The classifier attribute is named 'classifier' in T3 checkpoints and 'head'
    in T3.7 checkpoints; the name is kept so state_dict keys match exactly.
    """

    def __init__(self, width, head_name):
        super().__init__()
        layers = [nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        source = width
        for i, target in enumerate((width, width * 2, width * 4, width * 8)):
            layers += [ResidualBlock(source, target, 1 if i == 0 else 2),
                       ResidualBlock(target, target)]
            source = target
        self.features = nn.Sequential(*layers)
        self.head_name = head_name
        setattr(self, head_name, nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(source, 7)))

    def forward(self, x):
        return getattr(self, self.head_name)(self.features(x))


class Ensemble(nn.Module):
    """Equal-weight mean of softmax(model(x)) and softmax(model(flip(x))) over three models.

    Identical to the original log-space rule log((p_raw + p_flip) / 2) averaged over
    models, without the final log.
    """

    def __init__(self, models):
        super().__init__()
        self.w32, self.t3, self.w16 = models['w32'], models['t3'], models['w16']

    def forward(self, image):
        flipped = torch.flip(image, dims=[3])
        probs = [m(view).softmax(1) for m in (self.w32, self.t3, self.w16) for view in (image, flipped)]
        return torch.stack(probs).mean(0)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(model):
    """Digest of every state_dict name and tensor, as computed by the original project."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_model(checkpoints, spec):
    """Load one frozen checkpoint and prove it matches the manifest. Raises ValueError."""
    path = Path(checkpoints) / spec['checkpoint']
    if not path.is_file():
        raise ValueError('Checkpoint not found: %s' % path)
    if file_sha256(path) != spec['sha256']:
        raise ValueError('Checkpoint SHA-256 differs from the frozen manifest: %s' % path)
    cp = torch.load(path, map_location='cpu', weights_only=True)
    if (cp.get('format_version') != spec['format_version'] or cp.get('epoch') != spec['epoch']
            or tuple(cp.get('labels', ())) != LABELS or cp.get('preprocessing') != PREPROCESSING):
        raise ValueError('Checkpoint contract differs from the frozen manifest: %s' % path)
    t37 = spec['format_version'] == 37
    model = SmallResNet18(spec['width'], 'head' if t37 else 'classifier')
    model.load_state_dict(cp['model'] if t37 else cp['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    if sum(p.numel() for p in model.parameters()) != spec['parameters']:
        raise ValueError('Parameter count differs: %s' % spec['key'])
    if state_sha256(model) != spec['state_sha256']:
        raise ValueError('Tensor digest differs (architecture or weights changed): %s' % spec['key'])
    return model


def load_all(checkpoints):
    return {spec['key']: load_model(checkpoints, spec) for spec in MODELS}


def export(model, path, output_name):
    torch.onnx.export(
        model, torch.rand(2, 1, 48, 48), str(path), dynamo=False, opset_version=OPSET,
        do_constant_folding=True, input_names=['image'], output_names=[output_name],
        dynamic_axes={'image': {0: 'batch'}, output_name: {0: 'batch'}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoints', required=True, type=Path,
                        help='folder holding t3_06_unweighted_s42/, t37_w16_s101/, t37_w32_s101/')
    parser.add_argument('--out', type=Path, default=ROOT / 'models/onnx', help='output folder')
    parser.add_argument('--yunet', type=Path, default=YUNET, help='YuNet 2023mar ONNX (default: models/yunet)')
    args = parser.parse_args(argv)

    import onnx  # imported late so --help works without it

    try:
        models = load_all(args.checkpoints)
    except ValueError as exc:
        sys.exit('error: %s' % exc)
    for spec in MODELS:
        print('loaded %-3s epoch %-3d %9d params  tensor digest OK' % (spec['key'], spec['epoch'], spec['parameters']))

    args.out.mkdir(parents=True, exist_ok=True)
    targets = [(models[s['key']], s['key'] + '.onnx', 'logits') for s in MODELS]
    targets.append((Ensemble(models).eval(), 'emotionlab_ensemble.onnx', 'probabilities'))
    files = {}
    with torch.no_grad():
        for model, name, output in targets:
            path = args.out / name
            export(model, path, output)
            onnx.checker.check_model(onnx.load(str(path)))
            files[name] = {'sha256': file_sha256(path), 'bytes': path.stat().st_size, 'output': output}
            print('wrote %-26s %6.2f MB  onnx.checker OK' % (name, path.stat().st_size / 1e6))
    try:
        export_yunet(args.yunet, args.out / YUNET_OUT)
    except ValueError as exc:
        sys.exit('error: %s' % exc)
    path = args.out / YUNET_OUT
    files[YUNET_OUT] = {'sha256': file_sha256(path), 'bytes': path.stat().st_size,
                        'output': 'cls/obj/bbox/kps at strides 8, 16, 32'}
    print('wrote %-26s %6.2f MB  onnx.checker OK' % (YUNET_OUT, path.stat().st_size / 1e6))

    manifest = {
        'labels': list(LABELS), 'labels_zh': list(LABELS_ZH),
        'input': {'name': 'image', 'shape': ['batch', 1, 48, 48], 'dtype': 'float32',
                  'preprocessing': 'grayscale face crop, pixel / 255, range [0, 1]'},
        'ensemble': 'w32, t3, w16 x (raw, horizontal flip); equal-weight mean of six softmax outputs',
        'opset': OPSET, 'torch': torch.__version__, 'onnx': onnx.__version__,
        'sources': [{k: s[k] for k in ('key', 'checkpoint', 'epoch', 'parameters', 'sha256', 'state_sha256')}
                    for s in MODELS],
        'detector': {'source': 'models/yunet/face_detection_yunet_2023mar.onnx', 'sha256': YUNET_SHA256,
                     'license': 'MIT (models/yunet/LICENSE)',
                     'input': 'BGR float32 0..255, [1,3,H,W], H and W zero-padded to multiples of 32'},
        'files': files,
    }
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote manifest.json')


if __name__ == '__main__':
    main()
