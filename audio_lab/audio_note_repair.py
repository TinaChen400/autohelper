"""Repair only empty observations in hash-bound complete saved recordings."""
import copy,gc,hashlib,json
from pathlib import Path
from audio_lab.durable_io import write_json


def repair_empty_notes(folder,result,*,device='cuda'):
    from audio_lab.overall_delivery_review import current_sources,EmptyAudioNotes
    folder=Path(folder)
    try:current_sources(folder,result)
    except EmptyAudioNotes as exc:windows=exc.windows
    else:return result
    from audio_lab.direct_delivery_notes import observation_prompt,describe_window
    from audio_lab.gemma_audio_probe import Reviewer,chunks
    original={n:(folder/n).read_bytes() for n in ('direct_audio_sections.json','conversation_review.json')}
    sections={n:chunks(folder/(n+'.wav'),seconds=8 if device=='cpu' else 27) for n in {w[0] for w in windows}}
    work=[]
    for name,index,start,end in windows:
        matches=[audio for a,b,audio in sections[name] if abs(a-start)<1e-4 and abs(b-end)<1e-4]
        if len(matches)!=1:raise ValueError('Missing observation does not match the recorded audio window')
        work.append((name,index,start,end,matches[0]))
    repaired=copy.deepcopy(result);reviewer=None
    write_json(folder/'audio_note_repair.json',{'state':'repairing','missing_windows':[list(w) for w in windows],
               'audio_sha256':result['audio_sha256'],'other_observations_preserved':True})
    try:
        reviewer=Reviewer('cpu' if device=='cpu' else 'nf4')
        if device=='cuda' and not str(reviewer.model.device).startswith('cuda'):
            raise RuntimeError('Requested GPU note repair but model is not on CUDA')
        for name,index,start,end,audio in work:
            prompt=(observation_prompt(result['task_profile'])+
                    f' This is an extracted window from {start:.1f} to {end:.1f} seconds. '
                    'Speech cut at the window boundaries is not evidence of a defect in the original recording. '
                    'Do not report boundary cropping as an abrupt cutoff.')
            text=describe_window(reviewer,audio,prompt,device=device,folder=folder,name=name,start=start,end=end)
            repaired['audio_notes'][name][index]['text']=text
    except Exception as exc:
        write_json(folder/'audio_note_repair.json',{'state':'incomplete','error':str(exc),
                   'missing_windows':[list(w) for w in windows],'original_notes_unchanged':True})
        raise
    finally:
        del reviewer
        gc.collect()
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    # Recheck binding after inference; a concurrent change must not be overwritten.
    for name,data in original.items():
        if (folder/name).read_bytes()!=data:raise RuntimeError('Saved evidence changed during note repair; no repair committed')
    try:current_sources(folder,result)
    except EmptyAudioNotes as exc:
        if exc.windows!=windows:raise RuntimeError('Missing windows changed during note repair')
    backup=folder/'before_empty_note_repair';backup.mkdir(exist_ok=True)
    for name,data in original.items():
        target=backup/name
        if target.exists() and target.read_bytes()!=data:raise RuntimeError('Existing note backup differs; retained without overwrite')
        if not target.exists():target.write_bytes(data)
    repaired['validated_for_live_auto_submit']=False
    write_json(folder/'direct_audio_sections.json',repaired['audio_notes'])
    write_json(folder/'conversation_review.json',repaired)
    current_sources(folder,repaired)
    write_json(folder/'audio_note_repair.json',{'state':'complete','repaired_windows':[list(w) for w in windows],
               'audio_sha256':repaired['audio_sha256'],'other_observations_preserved':True,
               'fresh_audio_inference':True,'automatic_submit_allowed':False,
               'original_notes_sha256':hashlib.sha256(original['direct_audio_sections.json']).hexdigest()})
    return repaired
