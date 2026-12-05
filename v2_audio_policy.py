"""One full-evidence audio model for the registered V2 overall branch."""
import hashlib,json
from pathlib import Path
POLICY='v2_direct_audio_notes_without_auxiliary_v1'

class AuxiliaryOmitted(Exception):pass

def omit_auxiliary(folder,profile,device):
    from v2_policy import enabled,registered_overall_profile
    if (not enabled() or profile.get('required_answers')!=['overall']
            or profile.get('scope') not in ('spoken_delivery','conversation_overall')):return False
    if registered_overall_profile(profile).get('id') not in (
            'multiturn_conversation_elo_delivery','multiturn_conversation_elo_overall'):return False
    if device!='cuda':raise RuntimeError('V2 主音频分析必须使用GPU')
    from audio_lab.durable_io import write_json
    folder=Path(folder)
    write_json(folder/'phrase_interruption_check.json',{
        'state':'not_run','policy':POLICY,'scope':'auxiliary_not_required_for_single_overall',
        'audio_sha256':{n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'},
        'candidates':{},'automatic_vote_allowed':False,
        'reason':'Full recorded audio is evaluated by the primary audio-note model; no auxiliary observation fabricated.'})
    return True
