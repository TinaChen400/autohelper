"""Bind current controls using the already recognized whole-page task type."""
from conversation_form import checked_screen,rationale_minimum
from rating_reader import is_overall_rationale_heading,judgment_name
from v2_policy import phrase_match

def read(detector,image,previous=None,*,recognized_type=False,scope='conversation_overall'):
 try:return checked_screen(detector,image)
 except RuntimeError as original:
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
