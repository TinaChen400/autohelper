"""Read a saved rationale failure frame; never send live UI input."""
import argparse,json
from pathlib import Path
import cv2


def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    p=parser.parse_args().folder
    from vision import Detector
    from conversation_rationale import locate,field_text,readback_matches,field_character_count,owned_tail_remainder
    detector=Detector();image=cv2.imread(str(p/'rationale_readback_failure.png'))
    if image is None:raise ValueError('Saved readback frame required')
    box=locate(detector.rating_lines(image),image,detector)
    expected=json.loads((p/'overall_rationale.json').read_text(encoding='utf-8'))['text']
    calls=[];original=detector.ui_lines
    def traced(frame,**kwargs):
        rows=original(frame,**kwargs)
        calls.append({'shape':list(frame.shape),'reads':[{'text':t,'score':float(s)} for q,t,s in rows or []]})
        return rows
    detector.ui_lines=traced
    observed=field_text(detector,image,box,expected=expected)
    count=field_character_count(detector,image,box)
    result={'expected':expected,'observed':observed,'exact_readback_match':readback_matches(expected,observed),
            'field':box,'live_input_sent':False,'ocr_calls':calls,'visible_count':count,
            'counted_readback_match':readback_matches(expected,observed,actual_count=count),
            'verified_missing_tail':owned_tail_remainder(expected,observed,count)}
    (p/'multiscale_readback_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
