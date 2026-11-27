import json, os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
from collections import defaultdict

out = Path(__file__).resolve().parents[1] / 'notes' / 'model_inventory'
d = json.loads((out / 'scan.json').read_text(encoding='utf-8'))
lines = ['# 本机模型盘点（C 盘、D 盘）', '', '扫描日期：2026-11-24。用户要求：完整筛查 C、D 盘，并保存到本项目笔记。', '',
         '## 范围与限制', '',
         f"扫描时间：{d['started']} 至 {d['finished']}。递归枚举 C:\\、D:\\，包含隐藏目录；检查 {d['counts']['directories']:,} 个目录、{d['counts']['files']:,} 个文件。",
         f"发现 {len(d['candidates']):,} 个候选文件；{len(d['inaccessible']):,} 条访问/读取错误；{len(d['unfollowed_reparse_directories']):,} 个重解析目录未跟随，避免循环或跨卷。无法访问的内容不在已确认范围内。",
         '按权重扩展名、常见权重文件名、Ollama 清单/缓存、Hugging Face 缓存和模型配置识别。未知格式、压缩包内部、任意改名且无元数据的权重可能无法识别。未加载模型做推理，也未读取文件内容计算哈希。文件大小可能包含重复缓存、硬链接或快照引用，不代表独立模型占用。', '',
         '完整证据：[scan.json](model_inventory/scan.json)；逐文件清单：[model_files.csv](model_inventory/model_files.csv)。', '', '## Ollama 安装记录及权重完整性', '', '| 模型 | 本地权重检查 | 引用体积 GiB | 清单路径 |', '|---|---|---:|---|']
for m in d['ollama_manifests']:
    p = Path(m['path'])
    parts = p.parts
    i = next((i for i, x in enumerate(parts) if x.lower() == 'manifests'), None)
    model = '/'.join(parts[i+2:]) if i is not None else str(p)
    if '/' in model:
        a, b = model.rsplit('/', 1)
        model = a + ':' + b
    base = Path(*parts[:i]) if i is not None else p.parent
    refs = [m['manifest'].get('config') or {}] + (m['manifest'].get('layers') or [])
    missing, total, valid = [], 0, 0
    for ref in refs:
        digest = ref.get('digest')
        if not digest:
            continue
        blob = base / 'blobs' / digest.replace(':', '-')
        if blob.is_file():
            size = blob.stat().st_size
            total += size
            if ref.get('size') is not None and size != ref['size']:
                missing.append('大小不符:' + digest)
            else:
                valid += 1
        else:
            missing.append('缺失:' + digest)
    status = ('存在问题：' + ', '.join(missing)) if missing else f'引用文件存在、大小一致（{valid} 项）；未验证推理'
    if ':cloud' in model:
        status += '；cloud 标签不是本地完整大模型'
    lines.append(f'| {model} | {status} | {total/2**30:.2f} | `{p}` |')

lines += ['', '## Hugging Face 缓存模型', '', '| 缓存模型 | 候选文件数 | 候选文件体积 GiB | 位置 |', '|---|---:|---:|---|']
groups = defaultdict(list)
for r in d['candidates']:
    p = Path(r['path'])
    for i, part in enumerate(p.parts):
        if part.startswith('models--'):
            groups[str(Path(*p.parts[:i+1]))].append(r)
            break
for p, rs in sorted(groups.items()):
    name = Path(p).name.removeprefix('models--').replace('--', '/')
    lines.append(f'| {name} | {len(rs)} | {sum(x["bytes"] for x in rs)/2**30:.2f} | `{p}` |')

lines += ['', '## 其他模型权重候选（按目录）', '', '包含软件附带的小模型、训练检查点和可能误匹配文件；仅凭扩展名不能确认模型用途或可运行性。Python 路径文件、ONNX 测试数据和聊天记录等明显非业务权重不放入本表，全部原始匹配仍保留在 CSV。', '', '| 目录 | 文件数 | 大小 GiB | 文件示例 |', '|---|---:|---:|---|']
other = defaultdict(list)
for r in d['candidates']:
    if r['reason'] in ('ollama_blob', 'huggingface_blob') or 'models--' in r['path']:
        continue
    normalized = r['path'].lower().replace('\\', '/')
    if any(x in normalized for x in ('/onnx/backend/test/', '/conversations/', '/antigravity/implicit/')):
        continue
    if normalized.endswith('.pth') and '/site-packages/' in normalized and r['bytes'] < 4096:
        continue
    other[str(Path(r['path']).parent)].append(r)
for p, rs in sorted(other.items(), key=lambda x: (-sum(r['bytes'] for r in x[1]), x[0])):
    names = ', '.join(Path(r['path']).name for r in rs[:6])
    if len(rs) > 6:
        names += ' …（详见 CSV）'
    lines.append(f'| `{p}` | {len(rs)} | {sum(r["bytes"] for r in rs)/2**30:.3f} | {names} |')

lines += ['', '## 模型配置证据', '']
for c in d['model_configs']:
    cfg = c['config']
    description = {k: cfg[k] for k in ('model_type', 'architectures', '_class_name', '_name_or_path') if k in cfg}
    lines.append(f'- `{c["path"]}`：{json.dumps(description, ensure_ascii=False)}')
lines += ['', '## 无法访问的路径', '', '以下逐项保留错误；没有绕过系统权限。', '']
for e in d['inaccessible']:
    lines.append(f'- `{e["path"]}`：{e["error"]}')
lines += ['', '## 未跟随的重解析目录', '']
lines.extend(f'- `{p}`' for p in d['unfollowed_reparse_directories'])
(out.parent / '本机模型清单.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({'ollama': len(d['ollama_manifests']), 'huggingface': list(groups), 'other_directories': len(other), 'largest_other': [{'directory': p, 'files': [Path(r['path']).name for r in rs], 'gib': round(sum(r['bytes'] for r in rs)/2**30, 3)} for p, rs in sorted(other.items(), key=lambda x: -sum(r['bytes'] for r in x[1]))[:35]], 'configs': [{'path': c['path'], 'type': c['config'].get('model_type', c['config'].get('_class_name'))} for c in d['model_configs']]}, ensure_ascii=False, indent=2))
