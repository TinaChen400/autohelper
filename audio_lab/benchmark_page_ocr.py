"""Read-only OCR timing on a saved page or the assistant's selected window."""
import argparse
import json
from pathlib import Path
import time
import cv2


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path)
    parser.add_argument('--hwnd',type=int)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.image:
        image=cv2.imread(str(args.image))
    elif args.hwnd:
        from dynamic_app import grab
        image=grab(args.hwnd,max_width=2560,max_height=1600)[0]
        cv2.imwrite(str(args.output/'page.png'),image)
    else:
        parser.error('Specify --image or --hwnd')
    if image is None:raise ValueError('Unreadable page image')
    from isolated_ocr import IsolatedOCR
    from vision import Detector
    from conversation_auto import player_rows
    from conversation_ocr import refine_timer_lines,reread_player_rows
    from rating_reader import question_marker
    engine=IsolatedOCR(recognition_threads=args.threads,recognition_batch=args.batch)
    detector=Detector(ocr=engine)
    results={'input_sent':False,'threads':args.threads,'batch':args.batch,'timings':{}}
    def timed(name,call):
        start=time.perf_counter();value=call()
        results['timings'][name]=round(time.perf_counter()-start,3)
        return value
    try:
        lines=timed('page_cold',lambda:detector.ui_lines(image,max_aspect=120))
        lines=timed('timer_refinement',lambda:refine_timer_lines(detector,image,lines))
        players=player_rows(lines,image)
        if not {'A','B'}<=players.keys():
            lines=timed('player_refinement',lambda:reread_player_rows(detector,image,lines,players))
            players=player_rows(lines,image)
        identity=timed('identity_fresh',lambda:detector.read_question_marker(image,fresh=True))
        timed('page_cached',lambda:detector.ui_lines(image,max_aspect=120))
        results.update(identity=identity,players=players,lines=[{'text':t,'score':float(s)} for q,t,s in lines])
        (args.output/f'ocr_t{args.threads}_b{args.batch}.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in results.items() if k!='lines'}),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
