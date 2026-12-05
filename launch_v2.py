"""Explicit launcher for the isolated branch; leaves the original app alone."""
import os,runpy
from pathlib import Path
if __name__=='__main__':
    os.environ['AUTOHELPER_WORKFLOW_V2']='1'
    from v2_handbook import record
    record('launcher_started',branch='codex/overall-v2-20261204')
    runpy.run_path(str(Path(__file__).with_name('integrated_app.py')),run_name='__main__')
