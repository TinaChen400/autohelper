"""Replay real saved pixels and all Nov 12 failed identity observations."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    import cv2
    from vision import Detector
    from rating_reader import question_marker
    out=ROOT/'artifacts/nov12_reference_validation';out.mkdir(exist_ok=True)
    recovered=[]
    for p in sorted((ROOT/'artifacts/conversation_auto').glob('20261112_*')):
        try:failure=json.loads((p/'failure.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if 'Prompt/Run' not in failure.get('error',''):continue
        obs=json.loads((p/'last_observation.json').read_text(encoding='utf-8'))
        marker=question_marker([(r['box'],r['text'],r['score']) for r in obs['lines']])
        recovered.append({'folder':p.name,'marker':marker,'complete':set(dict(marker))=={'prompt','run'}})
    detector=Detector();pixels=[]
    for name in ('20261112_075005_193140','20261112_085553_653736'):
        image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/'missing_player_observation.png'))
        marker=detector.read_question_marker(image,fresh=True)
        # These archived failure screens are scrolled to the footer. They
        # must yield NO ID rather than inheriting an earlier question number.
        pixels.append({'folder':name,'marker':marker,'header_visible':False,'correctly_rejected':not marker})
        print(name,marker,flush=True)
    (out/'identity_validation.json').write_text(json.dumps({'saved_observations':recovered,'pixel_replays':pixels},indent=2),encoding='utf-8')
    if not all(x['complete'] for x in recovered) or not all(x['correctly_rejected'] for x in pixels):
        raise RuntimeError('Saved identity replay failed')


if __name__=='__main__':main()
