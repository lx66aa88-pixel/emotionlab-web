#!/usr/bin/env python3
"""Verify the exported EmotionLab ONNX models.

Give one or both checks:

  --checkpoints DIR   equivalence: ONNX vs the PyTorch checkpoints on synthetic inputs
  --csv FILE          accuracy on the FER2013 PublicTest split of icml_face_data.csv

    python tools/verify_onnx.py --checkpoints /path/to/EmotionLab/checkpoints
    python tools/verify_onnx.py --csv /path/to/icml_face_data.csv

Only the rows of the requested split are parsed (PublicTest by default); Training pixels
are never decoded.

  --csv FILE --split PrivateTest
      The held-out final evaluation of the frozen ensemble. It runs only when the ONNX
      files match manifest.json and the CSV is the frozen copy, and it writes its record
      to --record (default models/onnx/private_test.json), refusing to overwrite an
      existing record: PrivateTest is evaluated once and never used for selection.

Exit status: 0 all requested checks pass, 1 a check fails, 2 unusable input.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import LABELS, MODELS, ROOT, file_sha256  # noqa: E402

# Frozen record of the original project (results/t38_triple_tta_20261104/run01/summary.json).
DATA_SHA256 = '814f0782aac66709f820dec832c0876d0727cde102c94dd60fd2e519c09dbb63'
EXPECTED = {'samples': 3589, 'correct': 2606, 'macro_f1': 0.7219539014459306,
            'single_raw': {'w32': 2511, 't3': 2453, 'w16': 2459}}
ENSEMBLE = 'emotionlab_ensemble.onnx'


def fail_input(message):
    sys.stdout.flush()
    print('error: ' + message, file=sys.stderr)
    sys.exit(2)


def report(name, ok, detail):
    print('  [%s] %-44s %s' % ('PASS' if ok else 'FAIL', name, detail))
    return ok


def sessions(onnx_dir):
    import onnxruntime as ort
    names = [ENSEMBLE] + [s['key'] + '.onnx' for s in MODELS]
    missing = [n for n in names if not (onnx_dir / n).is_file()]
    if missing:
        fail_input('missing ONNX files in %s: %s (run tools/export_onnx.py first)' % (onnx_dir, ', '.join(missing)))
    return {n: ort.InferenceSession(str(onnx_dir / n), providers=['CPUExecutionProvider']) for n in names}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def check_manifest(onnx_dir):
    path = onnx_dir / 'manifest.json'
    if not path.is_file():
        print('  (no manifest.json, file digests not checked)')
        return True
    files = json.loads(path.read_text(encoding='utf-8'))['files']
    bad = [n for n, f in files.items() if file_sha256(onnx_dir / n) != f['sha256']]
    return report('ONNX files match manifest.json', not bad, ', '.join(bad) or '%d files' % len(files))


def synthetic_inputs(n, seed=0):
    """Four families of [0,1] inputs: noise, smooth blobs, gradients, left/right asymmetric."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    noise = torch.rand(n, 1, 48, 48, generator=g)
    smooth = F.interpolate(torch.rand(n, 1, 12, 12, generator=g), size=48, mode='bicubic',
                           align_corners=False).clamp(0, 1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 48), torch.linspace(0, 1, 48), indexing='ij')
    grad = torch.stack([a * xx + (1 - a) * yy for a in torch.rand(n, generator=g)]).unsqueeze(1)
    asym = smooth.clone()
    asym[..., :24] *= 0.4
    return torch.cat([noise, smooth, grad, asym]).float().contiguous()


def check_equivalence(onnx_dir, checkpoints, n):
    import torch
    from export_onnx import Ensemble, load_all
    print('\nEquivalence: ONNX vs PyTorch checkpoints (%d synthetic inputs)' % (4 * n))
    try:
        models = load_all(checkpoints)
    except ValueError as exc:
        fail_input(str(exc))
    s = sessions(onnx_dir)
    x = synthetic_inputs(n)
    xn = x.numpy()
    ok = check_manifest(onnx_dir)
    with torch.no_grad():
        ref = Ensemble(models).eval()(x).numpy()
        ref_logits = {k: m(x).numpy() for k, m in models.items()}
    out = s[ENSEMBLE].run(None, {'image': xn})[0]
    ok &= report('ensemble: same predicted class', (out.argmax(1) == ref.argmax(1)).all(),
                 '%d/%d' % ((out.argmax(1) == ref.argmax(1)).sum(), len(x)))
    diff = np.abs(out - ref).max()
    ok &= report('ensemble: max |probability diff| < 1e-4', diff < 1e-4, '%.2e' % diff)
    for spec in MODELS:
        k = spec['key']
        lo = s[k + '.onnx'].run(None, {'image': xn})[0]
        d, agree = np.abs(lo - ref_logits[k]).max(), (lo.argmax(1) == ref_logits[k].argmax(1)).sum()
        ok &= report('%s: same class, max |logit diff| < 1e-3' % k, agree == len(x) and d < 1e-3,
                     '%d/%d, %.2e' % (agree, len(x), d))
    started = time.perf_counter()
    single = np.concatenate([s[ENSEMBLE].run(None, {'image': xn[i:i + 1]})[0] for i in range(200)])
    per_face = 1000 * (time.perf_counter() - started) / 200
    d = np.abs(single - out[:200]).max()
    ok &= report('batch of 1 equals batched, diff < 1e-5', d < 1e-5, '%.2e, %.1f ms per face' % (d, per_face))
    return ok


def unreadable(path):
    fail_input('cannot read %s.\n'
               '  If it is an iCloud placeholder, download it first:  brctl download "%s"\n'
               '  EmotionLab archive copies also carry a deliberate "everyone deny read" ACL that keeps\n'
               '  PrivateTest isolated. Only the data owner should lift it for a run:\n'
               '    chmod -a "everyone deny read" FILE   ...run...   chmod +a "everyone deny read" FILE'
               % (path, path))


def load_split(path, split='PublicTest'):
    """Parse the rows of one split only. Returns float32 [N,1,48,48] in [0,1] and int labels."""
    try:
        stream = Path(path).open(newline='', encoding='utf-8-sig')
    except FileNotFoundError:
        fail_input('dataset not found: %s' % path)
    except PermissionError:
        unreadable(path)
    images, labels = [], []
    with stream:
        reader = csv.reader(stream)
        header = [h.strip() for h in next(reader)]
        if not {'emotion', 'Usage', 'pixels'}.issubset(header):
            fail_input('expected columns emotion, Usage, pixels; got %s' % header)
        col = {name: header.index(name) for name in ('emotion', 'Usage', 'pixels')}
        for line, row in enumerate(reader, 2):
            if row[col['Usage']].strip() != split:
                continue
            pixels = np.array(row[col['pixels']].split(), dtype=np.int64)
            label = int(row[col['emotion']])
            if pixels.size != 2304 or pixels.min() < 0 or pixels.max() > 255 or label not in range(7):
                fail_input('invalid %s row at line %d' % (split, line))
            images.append(pixels.astype(np.uint8).reshape(1, 48, 48))
            labels.append(label)
    if not labels:
        fail_input('no %s rows in %s' % (split, path))
    return np.stack(images).astype(np.float32) / 255.0, np.array(labels)


def macro_f1(pred, y):
    scores = []
    for c in range(len(LABELS)):
        tp = ((pred == c) & (y == c)).sum()
        wrong = ((pred == c) & (y != c)).sum() + ((pred != c) & (y == c)).sum()
        scores.append(2 * tp / (2 * tp + wrong) if tp + wrong else 0.0)
    return float(np.mean(scores))


def check_public_test(onnx_dir, csv_path):
    print('\nAccuracy: FER2013 PublicTest from %s' % csv_path)
    s = sessions(onnx_dir)
    ok = check_manifest(onnx_dir)
    x, y = load_split(csv_path)  # handles missing / locked files before hashing
    same_data = file_sha256(csv_path) == DATA_SHA256
    ok &= report('dataset is the frozen copy (SHA-256)', bool(same_data),
                 'match' if same_data else 'differs: expected values may not apply')
    ok &= report('PublicTest sample count', len(y) == EXPECTED['samples'], '%d' % len(y))
    started = time.perf_counter()
    pred = s[ENSEMBLE].run(None, {'image': x})[0].argmax(1)
    seconds = time.perf_counter() - started
    correct = int((pred == y).sum())
    ok &= report('ensemble correct = %d' % EXPECTED['correct'], correct == EXPECTED['correct'],
                 '%d/%d = %.6f%% (%.1f ms/img)' % (correct, len(y), 100 * correct / len(y), 1000 * seconds / len(y)))
    f1 = macro_f1(pred, y)
    ok &= report('ensemble macro F1 = %.6f%%' % (100 * EXPECTED['macro_f1']),
                 abs(f1 - EXPECTED['macro_f1']) < 1e-9, '%.6f%%' % (100 * f1))
    flipped = np.ascontiguousarray(x[..., ::-1])
    for spec in MODELS:
        k = spec['key']
        raw = softmax(s[k + '.onnx'].run(None, {'image': x})[0])
        flip = softmax(s[k + '.onnx'].run(None, {'image': flipped})[0])
        n_raw = int((raw.argmax(1) == y).sum())
        n_tta = int((((raw + flip) / 2).argmax(1) == y).sum())
        ok &= report('%s raw correct = %d' % (k, EXPECTED['single_raw'][k]),
                     n_raw == EXPECTED['single_raw'][k], '%d (raw+flip %d)' % (n_raw, n_tta))
    return ok


def evaluate_private_test(onnx_dir, csv_path, record_path):
    """One-time held-out evaluation of the frozen ensemble; writes a JSON record."""
    import onnxruntime
    print('\nFinal evaluation: FER2013 PrivateTest from %s' % csv_path)
    if record_path.exists():
        fail_input('%s already exists: PrivateTest has been evaluated. Read that record instead.' % record_path)
    s = sessions(onnx_dir)
    if not check_manifest(onnx_dir):
        print('\nONNX files differ from the frozen manifest: PrivateTest not touched.')
        return False
    try:
        data_sha = file_sha256(csv_path)
    except FileNotFoundError:
        fail_input('dataset not found: %s' % csv_path)
    except PermissionError:
        unreadable(csv_path)
    if data_sha != DATA_SHA256:
        fail_input('%s is not the frozen dataset copy (SHA-256 %s); PrivateTest not touched.' % (csv_path, data_sha))
    report('dataset is the frozen copy (SHA-256)', True, 'match')
    x, y = load_split(csv_path, 'PrivateTest')
    ok = report('PrivateTest sample count', len(y) == EXPECTED['samples'], '%d' % len(y))
    started = time.perf_counter()
    pred = s[ENSEMBLE].run(None, {'image': x})[0].argmax(1)
    seconds = time.perf_counter() - started
    correct = int((pred == y).sum())
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    per_class = {}
    for c, name in enumerate(LABELS):
        tp, support, predicted = int(confusion[c, c]), int(confusion[c].sum()), int(confusion[:, c].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {'support': support, 'precision': precision, 'recall': recall, 'f1': f1}
    f1 = macro_f1(pred, y)
    print('  ensemble: %d/%d = %.6f%%, macro F1 %.6f%% (%.1f ms/img)'
          % (correct, len(y), 100 * correct / len(y), 100 * f1, 1000 * seconds / len(y)))
    flipped = np.ascontiguousarray(x[..., ::-1])
    singles = {}
    for spec in MODELS:
        k = spec['key']
        raw = softmax(s[k + '.onnx'].run(None, {'image': x})[0])
        flip = softmax(s[k + '.onnx'].run(None, {'image': flipped})[0])
        singles[k] = {'raw_correct': int((raw.argmax(1) == y).sum()),
                      'raw_flip_correct': int((((raw + flip) / 2).argmax(1) == y).sum())}
        print('  %s: raw %d, raw+flip %d' % (k, singles[k]['raw_correct'], singles[k]['raw_flip_correct']))
    manifest = json.loads((onnx_dir / 'manifest.json').read_text(encoding='utf-8'))
    record = {
        'split': 'PrivateTest',
        'evaluated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'note': 'First and only PrivateTest evaluation of the frozen T3.8 ensemble. '
                'PrivateTest was never used for training, tuning or model selection.',
        'dataset_sha256': data_sha,
        'model': {'file': ENSEMBLE, 'sha256': manifest['files'][ENSEMBLE]['sha256']},
        'onnxruntime': onnxruntime.__version__,
        'samples': int(len(y)),
        'correct': correct,
        'accuracy': correct / len(y),
        'macro_f1': f1,
        'labels': list(LABELS),
        'per_class': per_class,
        'confusion_matrix': {'rows': 'true label', 'columns': 'predicted label', 'counts': confusion.tolist()},
        'single_models': singles,
        'public_test_for_reference': {'correct': EXPECTED['correct'], 'accuracy': EXPECTED['correct'] / EXPECTED['samples'],
                                      'macro_f1': EXPECTED['macro_f1']},
    }
    with record_path.open('x', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('  record written to %s' % record_path)
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--onnx', type=Path, default=ROOT / 'models/onnx', help='folder with the ONNX files')
    parser.add_argument('--checkpoints', type=Path, help='PyTorch checkpoint folder, for the equivalence check')
    parser.add_argument('--csv', type=Path, help='icml_face_data.csv, for the PublicTest accuracy check')
    parser.add_argument('--samples', type=int, default=1000, help='synthetic inputs per family (default 1000)')
    parser.add_argument('--split', choices=('PublicTest', 'PrivateTest'), default='PublicTest',
                        help='split read from --csv (PrivateTest: one-time final evaluation, see above)')
    parser.add_argument('--record', type=Path, default=ROOT / 'models/onnx/private_test.json',
                        help='where the PrivateTest record is written (never overwritten)')
    args = parser.parse_args(argv)
    if not (args.checkpoints or args.csv):
        parser.error('give --checkpoints, --csv or both')
    if args.split == 'PrivateTest' and not args.csv:
        parser.error('--split PrivateTest needs --csv')
    ok = True
    if args.checkpoints:
        ok &= check_equivalence(args.onnx, args.checkpoints, args.samples)
    if args.csv and args.split == 'PrivateTest':
        ok &= evaluate_private_test(args.onnx, args.csv, args.record)
    elif args.csv:
        ok &= check_public_test(args.onnx, args.csv)
    print('\n' + ('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
