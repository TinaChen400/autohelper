"""Revalidate whole attempts; never splice clocks or PCM from different plays."""
import json
from pathlib import Path
import shutil
import tempfile
import time

from .segment_session import segment


CAPTURE_FILES=('whole.wav','timeline.jsonl','capture_status.json','clip_manifest.json',
               'Input.wav','A.wav','B.wav','end_frame_confirmation.json','capture_end_frame.png','origin_page.png')


def recover_capture(folder):
    """Return the selected original source, restoring only a validated attempt."""
    folder=Path(folder)
    failures=[]
    candidates=[folder,*sorted((folder/'recovery_attempts').glob('failed_*'),reverse=True)]
    for candidate in candidates:
        if not all((candidate/name).exists() for name in ('whole.wav','timeline.jsonl')):
            failures.append(candidate.name+': 缺少录音或进度记录')
            continue
        try:
            if candidate==folder:
                try:segment(folder)
                except ValueError:
                    from .capture_end_evidence import confirm_saved_end_frame
                    if not confirm_saved_end_frame(folder):raise
                    segment(folder)
                return candidate
            with tempfile.TemporaryDirectory(prefix='capture_validation_',dir=folder) as temporary:
                staged=Path(temporary)
                for name in ('whole.wav','timeline.jsonl','capture_status.json','end_frame_confirmation.json','capture_end_frame.png','origin_page.png'):
                    if (candidate/name).exists():shutil.copy2(candidate/name,staged/name)
                # Old archives predate the metadata copy; they belong to the
                # same question folder and retain their own complete timeline.
                metadata=candidate/'session.json'
                if not metadata.exists():metadata=folder/'session.json'
                if metadata.exists():shutil.copy2(metadata,staged/'session.json')
                if (candidate/'session.json').exists() and (folder/'session.json').exists():
                    origin=json.loads(metadata.read_text(encoding='utf-8'))
                    current=json.loads((folder/'session.json').read_text(encoding='utf-8'))
                    if (origin.get('player_order')!=current.get('player_order') or
                            origin.get('question_marker')!=current.get('question_marker')):
                        raise ValueError('备份题目身份或播放器顺序不匹配')
                try:segment(staged)
                except ValueError:
                    from .capture_end_evidence import confirm_saved_end_frame
                    if not confirm_saved_end_frame(candidate):raise
                    for name in ('end_frame_confirmation.json','capture_end_frame.png','origin_page.png'):
                        if (candidate/name).exists():shutil.copy2(candidate/name,staged/name)
                    segment(staged)
                # Preserve even the interrupted replacement before restoring
                # raw PCM, its matching clock journal and derived clips.
                backup=folder/'recovery_attempts'/f'interrupted_{time.time_ns()}'
                backup.mkdir(parents=True)
                for name in CAPTURE_FILES:
                    if (folder/name).exists():shutil.copy2(folder/name,backup/name)
                for name in CAPTURE_FILES:
                    if (staged/name).exists():shutil.copy2(staged/name,folder/name)
                (folder/'capture_restored.json').write_text(json.dumps({
                    'source':str(candidate),'interrupted_capture':str(backup),
                    'validated':True,'whole_attempt_restored':True},ensure_ascii=False,indent=2),encoding='utf-8')
                return candidate
        except (OSError,ValueError) as exc:
            failures.append(candidate.name+': '+str(exc))
    raise ValueError('；'.join(failures) or '没有完整录音可恢复')
