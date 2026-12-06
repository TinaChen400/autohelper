"""Bind current controls using the already recognized whole-page task type."""
from conversation_form import checked_screen,rationale_minimum
from rating_reader import is_overall_rationale_heading,judgment_name
from v2_policy import phrase_match

def reuse_current(flow,bound,image,began):
 import time
 from audio_lab.durable_io import write_json
 try:
  from v2_result_form import return_to_form
  quick=return_to_form(flow,bound,image,began)
  if quick is not None:image,screen=quick
  else:screen=read(flow.detector,image,bound[1])
 except RuntimeError as exc:
  # Retain the verified schema as context for discovery, never its geometry.
  flow.log('prefetch_geometry_rejected_after_navigation',error=str(exc),cached_coordinates_used=False)
  return None
 flow.prefetched_form=(image,screen)
 flow.prefetch_template=(image,screen)
 write_json(flow.folder/'form_prefetch_reuse.json',{'reuse_seconds':time.monotonic()-began,
     'fresh_header_verified_by_caller':True,'layout_verified':True,'ocr_repeated':True,
     'fresh_semantic_controls_verified':True,'cached_coordinates_used':False})
 return image,screen

def read(detector,image,previous=None,*,recognized_type=False,scope='conversation_overall'):
 try:
  screen=checked_screen(detector,image)
  if screen.get('overall_only') or [r['key'] for r in screen.get('rows',[])]!=['overall']:return screen
  # The legacy dynamic panel can succeed with only the choice row above the
  # fold. That is not a complete rationale form and must not bypass v2 fill.
  original=RuntimeError('v2 单项评分区尚未完整核验理由与页尾，请显示完整表单。')
 except RuntimeError as error:
  original=error
  if not recognized_type and not (previous or {}).get('overall_only'):raise original
  screen=checked_screen(detector,image,keys=('overall',))
 lines=detector.rating_lines(image);text=' '.join(t for _,t,s in lines if s>=.8)
 reasons=[t for _,t,s in lines if s>=.8 and is_overall_rationale_heading(t)]
 if (len(screen['rows'])!=1 or screen['rows'][0]['key']!='overall' or len(screen['submit_boxes'])!=1
      or {judgment_name(n) for n in screen['rows'][0]['options']}!={'A','B','Both Good','Both Bad'}
      or len(reasons)!=1 or rationale_minimum(reasons[0])!=50
      or phrase_match(text,'cannot evaluate this pair')<.8):raise original
 actual_scope='spoken_delivery' if phrase_match(text,'judge how it is spoken')>=.8 else (previous or {}).get('preference_scope',scope)
 return {**screen,'overall_only':True,'rationale_required':True,'rationale_minimum_characters':50,
          'preference_scope':actual_scope,'overall_form_top':max(0,screen['rows'][0]['label_box'][1]-10),
          'v2_schema_basis':'recognized_whole_page_plus_current_single_row_rationale_limit_and_footer',
          'old_coordinates_reused':False}
