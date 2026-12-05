"""V2 regression launcher: never omit the explicit CUDA OCR requirement."""
import os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':runpy.run_path(str(ROOT/'scripts/check_original_audio_regressions.py'),run_name='__main__')
