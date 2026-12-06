"""One explicitly launched, no-submit retest may replace its own old choice."""
import os,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def install(flow):
    name=os.environ.pop('AUTOHELPER_V2_RETEST_OWNED_FORM',None)
    if not name or flow.submit:return
    path=Path(name).resolve()
    if not path.is_relative_to(ROOT/'artifacts'):raise RuntimeError('V2复测归属凭证不在本地证据目录。')
    receipt=json.loads(path.read_text(encoding='utf-8'))
    source=(ROOT/receipt['previous_input_file']).resolve()
    if not source.is_relative_to(ROOT/'artifacts') or hashlib.sha256(source.read_bytes()).hexdigest()!=receipt['previous_input_sha256']:
        raise RuntimeError('V2复测前已填理由归属凭证不一致。')
    previous=json.loads(source.read_text(encoding='utf-8'))
    if dict(previous['identity'])!=receipt['identity'] or previous['text']!=receipt['previous_text']:
        raise RuntimeError('V2复测归属题号或原文不一致。')
    flow.mouse.v2_owned_retest_form=receipt
    flow.force_fresh_retest=True
    flow.log('fresh_retest_requested',archive_reuse_disabled=True,submit_allowed=False)

def prior_choice(mouse,folder,row,submit):
    receipt=getattr(mouse,'v2_owned_retest_form',None)
    if not isinstance(receipt,dict) or submit:return None
    try:current=dict(json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8')))
    except (OSError,ValueError,TypeError):return None
    from rating_reader import judgment_name
    actual=judgment_name(row.get('selected'))
    if (current!=receipt.get('identity') or row.get('selection_state')!='selected'
            or actual!=receipt.get('previous_choice') or actual not in ('A','B','Both Good','Both Bad')):return None
    return actual
