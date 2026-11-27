"""Keep validated prefix audio and a complete B replay in separate clock domains."""
import hashlib
import json
from pathlib import Path
import shutil

from audio_lab.durable_io import write_json


def source_hashes(folder):
    return {n:hashlib.sha256((folder/n).read_bytes()).hexdigest()
            for n in ('whole.wav','timeline.jsonl','session.json','capture_status.json')}


def prefix_capture(folder):
    from audio_lab.segment_session import segment
    metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    order=tuple(metadata['player_order'])
    if order not in (('A','B'),('Input','A','B')):raise ValueError('补录题型不匹配')
    return segment(folder,player_order=order[:-1],trailing_successor='B')


def install_repair(folder,replay):
    folder=Path(folder);replay=Path(replay)
    receipt={'version':1,'target':'B','replay':str(replay.resolve().relative_to(folder.resolve())),
             'original_sha256':source_hashes(folder),'replay_sha256':source_hashes(replay)}
    manifest=validate_repair(folder,receipt)
    write_json(folder/'player_repair.json',receipt)
    return manifest


def validate_repair(folder,receipt=None):
    from audio_lab.segment_session import segment
    folder=Path(folder)
    if receipt is None:receipt=json.loads((folder/'player_repair.json').read_text(encoding='utf-8'))
    replay=(folder/receipt['replay']).resolve()
    if not replay.is_relative_to(folder.resolve()) or replay==folder.resolve():
        raise ValueError('补录来源不在本题目录内')
    if receipt.get('version')!=1 or receipt.get('target')!='B':raise ValueError('补录记录不受支持')
    if source_hashes(folder)!=receipt['original_sha256'] or source_hashes(replay)!=receipt['replay_sha256']:
        raise ValueError('补录来源已变化，不能复用片段')
    original=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    replacement=json.loads((replay/'session.json').read_text(encoding='utf-8'))
    if (not original.get('question_marker') or original['question_marker']!=replacement.get('question_marker')
            or replacement.get('player_order')!=['B'] or replacement.get('capture_kind')!='single_player_repair'):
        raise ValueError('补录题目身份或播放器不匹配')
    # Revalidate raw recordings, not just the previously emitted clips.
    prefix=prefix_capture(folder)
    suffix=segment(replay)
    manifest={**prefix,'player_order':original['player_order'],
              'task_type':'ab_only' if original['player_order']==['A','B'] else 'reference_ab',
              'boundary_method':'independently validated captures; no PCM or clock splicing',
              'separate_clock_domains':True,
              'sources':{n:{'folder':'.','sha256':receipt['original_sha256']} for n in prefix['player_order']}}
    for field in ('bounds_seconds','estimates'):
        manifest[field]={**prefix[field],'B':suffix[field]['B']}
    manifest['sources']['B']={'folder':receipt['replay'],'sha256':receipt['replay_sha256']}
    shutil.copy2(replay/'B.wav',folder/'B.wav')
    write_json(folder/'clip_manifest.json',manifest)
    return manifest
