"""Explicitly authorized single-pass candidates; never claim swap validation."""
def allowed(result,answers,screen,authorized):
 from v2_policy import enabled
 from v2_single_comparison import applicable,PROTOCOL,fingerprint
 from v2_reason_style import input_valid
 r=result.get('overall_delivery_review',{});runtime=r.get('runtime',{})
 return bool(enabled() and authorized and applicable(result) and screen.get('overall_only') is True
   and [row['key'] for row in screen.get('rows',[])]==['overall'] and set(answers)=={'overall'}
   and result.get('delivery_reviewed_overall')==answers['overall'] and result.get('state')=='candidate_ready'
   and r.get('protocol')==PROTOCOL and r.get('state')=='ready' and r.get('comparison_count')==1
   and r.get('order')==['A','B'] and r.get('swap_check_performed') is False
   and r.get('implementation_sha256')==fingerprint() and r.get('audio_sha256')==result.get('audio_sha256')
   and r.get('question_identity')==result.get('question_identity') and r.get('choice')==answers['overall']
   and r.get('candidate',{}).get('choice')==answers['overall'] and r.get('candidate',{}).get('text')==r.get('text')
   and input_valid(r.get('text'),answers.get('overall')) and result.get('inference_device')=='cuda'
   and isinstance(runtime.get('size'),int) and runtime['size']>0 and runtime.get('size_vram')==runtime['size'])
