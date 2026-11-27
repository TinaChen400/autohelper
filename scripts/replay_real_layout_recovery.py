"""Recover genuine failed remote frames without native input or audio output."""
import json,sys,time,hashlib
from pathlib import Path
from unittest.mock import Mock
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    import cv2
    from vision import Detector
    from conversation_auto import ConversationAuto
    source=ROOT/'artifacts/conversation_auto/20261112_163531_016876'
    path=source/'player_supplement_limit_A.png';image=cv2.imread(str(path))
    identity=tuple(map(tuple,json.loads((source/'identity.json').read_text(encoding='utf-8'))))
    before=hashlib.sha256(path.read_bytes()).hexdigest();rows=[];detector=Detector()
    for name in ('A','B'):
        f=ConversationAuto.__new__(ConversationAuto);f.identity=identity;f.player_layout_identity=identity
        f.hwnd=0;f.folder=ROOT/'artifacts'/('real_layout_recovery_'+name+'_'+str(time.time_ns()));f.folder.mkdir()
        f.capture=object();capture=f.capture;f.send=lambda *a:None;f.mouse=Mock()
        f.grab=lambda h:(image,None);f.activity_glide=lambda *a:None;f.detector=detector
        f.identity_patch=cv2.imread(str(source/'bound_identity_pixels.png'))
        f.auto_rebind_players=True;f.player_supplement_scans=2
        began=time.monotonic();player=f.charge_player_supplement(name,'replay_original_failure',image=image)
        _,verified=f.read_player(player)
        row={'player':name,'timer':verified['timer'],'control':verified['control'],'seconds':time.monotonic()-began,
             'capture_object_preserved':f.capture is capture,'rebinds':len(f.rebound_player_names),
             'native_input':False,'source_sha256':before,'source':str(path),'source_unchanged':hashlib.sha256(path.read_bytes()).hexdigest()==before}
        assert row['capture_object_preserved'] and row['source_unchanged'] and row['rebinds']==1
        f.mouse.click_box.assert_not_called();rows.append(row)
    (ROOT/'artifacts/real_layout_recovery_report.json').write_text(json.dumps({'cases':rows,'passed':True,
        'limits':'Real frozen failed frames and production recovery code; no live input or live recording is claimed.'},indent=2),encoding='utf-8')
    print(json.dumps(rows))

if __name__=='__main__':main()
