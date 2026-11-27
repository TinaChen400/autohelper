"""Read-only whole-volume model discovery; outputs audit evidence into project notes."""
import os, json, time, stat
from pathlib import Path
from datetime import datetime

OUT = Path(__file__).resolve().parents[1] / 'notes' / 'model_inventory'
OUT.mkdir(parents=True, exist_ok=True)
EXT = {'.gguf', '.ggml', '.safetensors', '.onnx', '.pt', '.pth', '.ckpt', '.tflite', '.pb', '.h5', '.hdf5', '.caffemodel', '.mlmodel', '.mlpackage', '.ort', '.weights', '.pdparams', '.pdmodel', '.pdiparams', '.engine'}
SPECIAL = {'pytorch_model.bin', 'model.bin', 'adapter_model.bin', 'tf_model.h5', 'flax_model.msgpack', 'consolidated.00.pth'}
records, errors, links, manifests, configs = [], [], [], [], []
counts = {'directories': 0, 'files': 0, 'bytes_candidates': 0}
started = datetime.now().astimezone().isoformat()
last = time.monotonic()

def error(e):
    errors.append({'path': e.filename, 'error': str(e)})

for root in ['C:\\', 'D:\\']:
    for base, dirs, files in os.walk(root, topdown=True, onerror=error, followlinks=False):
        counts['directories'] += 1
        kept = []
        for name in dirs:
            p = os.path.join(base, name)
            try:
                s = os.lstat(p)
                if getattr(s, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    links.append(p)
                else:
                    kept.append(name)
            except OSError as e:
                error(e)
        dirs[:] = kept
        lowbase = base.lower().replace('\\', '/')
        for name in files:
            counts['files'] += 1
            p = os.path.join(base, name)
            low = name.lower()
            suffix = os.path.splitext(low)[1]
            reason = None
            if suffix in EXT or low in SPECIAL or (low.endswith('.bin') and ('model' in low or low.startswith('ggml'))):
                reason = 'weight_extension_or_name'
            elif '/.ollama/models/blobs' in lowbase or ('/models/blobs' in lowbase and low.startswith('sha256')):
                reason = 'ollama_blob'
            elif '/huggingface/hub/models--' in lowbase and '/blobs' in lowbase:
                reason = 'huggingface_blob'
            if reason:
                try:
                    s = os.stat(p)
                    records.append({'path': p, 'bytes': s.st_size, 'reason': reason, 'symlink': os.path.islink(p)})
                    counts['bytes_candidates'] += s.st_size
                except OSError as e:
                    error(e)
            if '/manifests/' in lowbase and ('ollama' in lowbase or '/models/manifests/' in lowbase):
                try:
                    obj = json.loads(Path(p).read_text(encoding='utf-8'))
                    manifests.append({'path': p, 'manifest': obj})
                except (OSError, ValueError) as e:
                    errors.append({'path': p, 'error': str(e)})
            if low in {'config.json', 'model_index.json', 'modules.json'} and any(x in lowbase for x in ('models', 'huggingface', 'whisper', 'torch', 'checkpoints')):
                try:
                    if os.path.getsize(p) < 1024 * 1024:
                        obj = json.loads(Path(p).read_text(encoding='utf-8'))
                        if any(k in obj for k in ('model_type', 'architectures', '_class_name', 'model', 'd_model')):
                            configs.append({'path': p, 'config': obj})
                except (OSError, ValueError):
                    pass
        if time.monotonic() - last > 20:
            print(json.dumps({'progress': counts, 'current': base}, ensure_ascii=False), flush=True)
            last = time.monotonic()

result = {'started': started, 'finished': datetime.now().astimezone().isoformat(), 'roots': ['C:\\', 'D:\\'], 'counts': counts, 'candidates': records, 'ollama_manifests': manifests, 'model_configs': configs, 'inaccessible': errors, 'unfollowed_reparse_directories': links}
(OUT / 'scan.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
import csv
with (OUT / 'model_files.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['path', 'bytes', 'reason', 'symlink'])
    w.writeheader()
    w.writerows(records)
print(json.dumps({'finished': True, 'counts': counts, 'candidates': len(records), 'manifests': len(manifests), 'configs': len(configs), 'errors': len(errors), 'reparse_directories': len(links)}, ensure_ascii=False), flush=True)
