"""Direct-audio tie consistency checks; never substitute a preference vote."""
import hashlib,json,wave
from pathlib import Path
from audio_lab.durable_io import write_json
ROOT=Path(__file__).resolve().parent
PROTOCOL='paired_audio_tie_check_v1'

def original_overall_flow(profile):
    """Known single-overall production branch; extra audio passes are offline."""
    registered={'multiturn_conversation_elo_delivery':('overall_preference_with_delivery_rationale','spoken_delivery'),
                'multiturn_conversation_elo_overall':('overall_preference_with_rationale','conversation_overall')}
    return (profile.get('required_answers')==['overall'] and registered.get(profile.get('id'))==
            (profile.get('question_variant'),profile.get('scope')))


def applicable(profile):
    if original_overall_flow(profile):return False
    return ('overall' in profile.get('required_answers',[]) and profile.get('scope') in ('spoken_delivery','conversation_overall')
            and profile.get('speaker_mode','two_speaker') in ('two_speaker','single_narrator'))

def source_hash():
    return hashlib.sha256((ROOT/'models/gemma4-e2b-audio/source.json').read_bytes()+
                          (ROOT/'gemma_audio_probe.py').read_bytes()+
                          (ROOT/'delivery_rubric.py').read_bytes()).hexdigest()

def build(folder,reviewer,*,speaker_mode='two_speaker',preference_scope='spoken_delivery'):
    folder=Path(folder)
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
    row={'protocol':PROTOCOL,'audio_sha256':hashes,'model_source_sha256':source_hash(),
         'order_checks':{},'automatic_vote_allowed':False,'speaker_mode':speaker_mode,'preference_scope':preference_scope}
    try:
        for label,order in (('AB','AB'),('BA','BA')):
            write_json(folder/'analysis_progress.json',{'phase':'paired_audio_tie_check','order':list(order)})
            options={'speaker_mode':speaker_mode} if speaker_mode=='single_narrator' else {}
            if preference_scope=='conversation_overall':options.update(preference_scope=preference_scope,speaker_mode=speaker_mode)
            row['order_checks'][label]=reviewer.ask([folder/(n+'.wav') for n in order],**options)
        if any(hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest()!=hashes[n] for n in 'AB'):
            raise ValueError('Audio changed during paired comparison')
        row['state']='complete'
    except (OSError,ValueError,RuntimeError) as exc:
        row.update(state='unavailable',error=str(exc))
    write_json(folder/'paired_audio_tie_check.json',row)
    return row

def assess(folder,profile,hashes,choice):
    if choice not in ('Both Good','Both Bad') or not applicable(profile):return None
    failed={'supported':False,'reason':'direct_audio_tie_check_unavailable'}
    try:
        folder=Path(folder);row=json.loads((folder/'paired_audio_tie_check.json').read_text(encoding='utf-8'))
        if (row.get('protocol')!=PROTOCOL or row.get('state')!='complete' or row.get('audio_sha256')!=hashes
                or row.get('model_source_sha256')!=source_hash()):return failed
        if row.get('speaker_mode','two_speaker')!=profile.get('speaker_mode','two_speaker'):return failed
        if row.get('preference_scope','spoken_delivery')!=profile.get('scope'):return failed
        if any(hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest()!=hashes.get(n) for n in 'AB'):return failed
        for label,order in (('AB','AB'),('BA','BA')):
            check=row['order_checks'][label]
            for mapped,original in zip('AB',order):
                with wave.open(str(folder/(original+'.wav'))) as wav:duration=wav.getnframes()/wav.getframerate()
                end=0.
                for interval in check['coverage'][mapped]:
                    if abs(interval['start']-end)>.001 or interval['end']<=end:return failed
                    end=interval['end']
                if abs(end-duration)>.03:return failed
        first=row['order_checks']['AB']['choice'];second=row['order_checks']['BA']['choice']
        back={'A':'B','B':'A'}.get(second,second)
        consistent=first if first==back and first!='Unknown' and not (hashes['A']==hashes['B'] and first in ('A','B')) else 'Unknown'
        return {'supported':consistent==choice,'reason':'direct_audio_tie_agrees' if consistent==choice else 'direct_audio_comparison_does_not_support_tie',
                'consistent_choice':consistent,'evidence_sha256':hashlib.sha256((folder/'paired_audio_tie_check.json').read_bytes()).hexdigest()}
    except (OSError,ValueError,TypeError,KeyError,wave.Error):return failed
