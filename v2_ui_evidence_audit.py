"""Exact offline provenance check; never relax a production result loader."""
import hashlib

def prior_rating_hash_matches(source,expected):
    """Only undo the exact V2-only contour dispatch, not arbitrary UI edits."""
    current=("    import os\n"
        "    if os.environ.get('AUTOHELPER_WORKFLOW_V2') == '1':\n"
        "        from v2_geometry import contour_bounds\n"
        "        forms=[contour_bounds(c) for c in contours]\n"
        "    else:\n"
        "        forms=[cv2.boundingRect(c) for c in contours]\n")
    source=source.replace('\r\n','\n')
    if source.count(current)!=1:return False
    previous=source.replace(current,"    forms=[cv2.boundingRect(c) for c in contours]\n")
    return any(hashlib.sha256(s.encode('utf-8')).hexdigest()==expected for s in
               (previous,previous.replace('\n','\r\n')))

def prior_checker_hash_matches(source,expected):
    rating_block=("                if 'rating_reader.py' in changed:\n"
      "                    from v2_ui_evidence_audit import prior_rating_hash_matches\n"
      "                    expected_rating=previous['source_sha256']['rating_reader.py']\n"
      "                    if not prior_rating_hash_matches((ROOT/'rating_reader.py').read_text(encoding='utf-8'),expected_rating):raise\n"
      "                    current['source_sha256']['rating_reader.py']=expected_rating\n")
    source=source.replace('\r\n','\n')
    if rating_block in source:
        if source.count(rating_block)!=1:return False
        source=source.replace(rating_block,'').replace(
          "{'conversation_rationale.py','vision.py','human_mouse.py','rating_reader.py'}",
          "{'conversation_rationale.py','vision.py','human_mouse.py'}")
    old="                if not changed or set(changed)-{'conversation_rationale.py','vision.py'}:raise\n"
    new="                if not changed or set(changed)-{'conversation_rationale.py','vision.py','human_mouse.py'}:raise\n"
    block=("                if 'human_mouse.py' in changed:\n"
      "                    from v2_ui_evidence_audit import prior_mouse_hash_matches\n"
      "                    expected_mouse=previous['source_sha256']['human_mouse.py']\n"
      "                    if not prior_mouse_hash_matches((ROOT/'human_mouse.py').read_text(encoding='utf-8'),expected_mouse):raise\n"
      "                    current['source_sha256']['human_mouse.py']=expected_mouse\n"
      "                    if current==previous and row.get('state')=='ready':\n"
      "                        reused_ui_only=True\n"
      "                        valid.append(row.get('fresh_audio_inference') is True)\n"
      "                        continue\n")
    source=source.replace('\r\n','\n')
    if source.count(new)!=1 or source.count(block)!=1:return False
    previous=source.replace(block,'').replace(new,old)
    return any(hashlib.sha256(s.encode('utf-8')).hexdigest()==expected for s in (previous,previous.replace('\n','\r\n')))

def prior_mouse_hash_matches(source,expected):
    source=source.replace('\r\n','\n')
    optional=("                correction=getattr(self,'reason_char_correction',None)\n"
      "                if correction is not None and not replace_owned_text and not append_owned_tail:\n"
      "                    correction(char,index,input_guard,paced_wait)\n"
      "                    input_guard()\n")
    loop="            for index,(char,(hold,after)) in enumerate(zip(text,plan)):\n"
    if optional in source:
        if source.count(optional)!=1 or source.count(loop)!=1:return False
        source=source.replace(optional,'').replace(loop,"            for char,(hold,after) in zip(text,plan):\n")
    patches=[(
        "            planner=getattr(self,'reason_typing_plan',english_typing_plan)\n"
        "            lead,plan=planner(text,self.rng,quick=getattr(self,'fast_reason_typing',False) is True)\n",
        "            lead,plan=english_typing_plan(text,self.rng,quick=getattr(self,'fast_reason_typing',False) is True)\n"),(
        "                    press(key,shift,release_repeats=getattr(self,'atomic_release_repeats',3),\n"
        "                          release_interval=getattr(self,'atomic_release_interval',.12))\n",
        "                    press(key,shift)\n")]
    source=source.replace('\r\n','\n')
    for current,previous in patches:
        if source.count(current)!=1:return False
        source=source.replace(current,previous)
    return any(hashlib.sha256(s.encode('utf-8')).hexdigest()==expected for s in (source,source.replace('\n','\r\n')))
