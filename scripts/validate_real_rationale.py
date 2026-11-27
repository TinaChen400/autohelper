import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import cv2
    from vision import Detector
    from conversation_rationale import locate,field_text,reason
    p=ROOT/'artifacts/conversation_auto/20261112_133914_222178'
    image=cv2.imread(str(p/'submit_validation_failure.png'));d=Detector()
    lines=d.ui_lines(image,max_aspect=24)
    (ROOT/'artifacts/real_archive_acceptance/rationale_lines.json').write_text(json.dumps([{'box':q.tolist(),'text':t,'score':s} for q,t,s in lines]),encoding='utf-8')
    box=locate(lines,image)
    review=json.loads((p/'conversation_review.json').read_text(encoding='utf-8'))
    text=reason(review,{'overall':'B'})
    result={'source':str(p/'submit_validation_failure.png'),'native_pixels':True,'native_input':False,
        'field':box,'contents':field_text(d,image,box),'reason':text,'length':len(text)}
    (ROOT/'artifacts/real_archive_acceptance/rationale_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))
if __name__=='__main__':main()
