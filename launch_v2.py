"""Explicit launcher for the isolated branch; leaves the original app alone."""
import os,runpy
from pathlib import Path
if __name__=='__main__':
    os.environ['AUTOHELPER_WORKFLOW_V2']='1'
    from v2_handbook import record
    record('launcher_started',branch='codex/overall-v2-20261204')
    # The original and isolated GUIs previously had identical captions, which
    # made an old launch shortcut look like the new version.
    import compact_ui
    original_dashboard=compact_ui.build_dashboard
    def tagged_dashboard(app):
        original_dashboard(app)
        app.root.title('向日葵助手 · V2 独立版')
    compact_ui.build_dashboard=tagged_dashboard
    runpy.run_path(str(Path(__file__).with_name('integrated_app.py')),run_name='__main__')
