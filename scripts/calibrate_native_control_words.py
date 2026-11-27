"""Harvest control words from original, OCR-verified remote screenshots."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import cv2,numpy as np
    from vision import Detector
    from conversation_auto import player_rows
    from player_visual_profiles import button_mask
    sources=[('20261112_140015_576933/player_supplement_limit_A.png','A',375),
             ('20261112_133125_413745/player_supplement_1_A.png','A',375),
             ('20261112_133125_413745/player_supplement_2_A.png','A',375),
             ('20261112_133512_037579/player_supplement_limit_B.png','B',765)]
    detector=Detector();controls=[];provenance=[]
    for name,player,top in sources:
        path=ROOT/'artifacts/conversation_auto'/name;image=cv2.imread(str(path))
        crop=image[top:top+130,620:810]
        raw=detector.ui_lines(cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
        lines=[(np.asarray(q)/3+[620,top],t,s) for q,t,s in raw or []]
        found=player_rows(lines,image).get(player)
        if found is None:raise RuntimeError('Native control OCR incomplete: '+name)
        mask,_=button_mask(image,found);label='play' if found['control'].startswith('play ') else found['control']
        controls.append([mask.astype(int).tolist(),label])
        provenance.append({'source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                           'player':found,'label':label,'mask_shape':mask.shape,'native_pixels':True,'redrawn':False})
        print(name,label,mask.shape,flush=True)
    if not {'pause','resume','play'}<={c for _,c in controls}:raise RuntimeError('Missing native state coverage')
    (ROOT/'assets/native_player_controls.json').write_text(json.dumps({'controls':controls,'provenance':provenance},indent=2),encoding='utf-8')
if __name__=='__main__':main()
