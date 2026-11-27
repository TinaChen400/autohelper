"""Run one isolated compatibility probe without replacing installed libraries."""
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'omni_legacy_runtime'))
os.environ['AUTOHELPER_AUDIT_SUFFIX']='_legacy'
os.environ['HF_HUB_OFFLINE']='1'
targets={'audio_path':'audit_audio_path.py','quality':'audit_conversation_quality.py','review':'conversation_review.py'}
if len(sys.argv)<2 or sys.argv[1] not in targets:raise SystemExit('Expected audio_path, quality, or review')
target=targets[sys.argv[1]]
sys.argv=[str(ROOT/target),*sys.argv[2:]]
import transformers
if transformers.__version__!='4.52.3':raise RuntimeError('Isolated runtime not loaded')
runpy.run_path(str(ROOT/target),run_name='__main__')
