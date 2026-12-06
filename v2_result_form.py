"""Same-question result navigation: verified badge, one observed wheel burst."""
import time
import numpy as np

def header_view(flow):
    if not getattr(flow,'v2_result_handoff',False):return None
    ref=getattr(flow,'v2_fast_identity_reference',None)
    if not isinstance(ref,dict) or dict(ref.get('identity',()))!=dict(flow.identity):return None
    flow.mouse.check()
    image=flow.grab(flow.hwnd)[0]
    if image.shape!=ref['shape']:return None
    x,y,r,b=ref['box'];crop=image[y:b,x:r]
    from rating_reader import question_marker
    proof=ref.get('lines',())
    exact=crop.shape==ref['pixels'].shape and np.array_equal(crop,ref['pixels'])
    if not exact:
        from v2_badge_reader import native_text
        marker,proof,_=native_text(flow.detector,image,(max(0,x-4),max(0,y-4),min(image.shape[1],r+4),min(image.shape[0],b+4)))
    else:marker=question_marker(proof)
    if not marker:return None
    if dict(marker)!=dict(flow.identity):raise RuntimeError('V2 结果回填前真实题号已变化，保留旧结果，不点击。')
    flow.log('result_header_verified_locally',exact_badge_pixels=exact,whole_page_ocr=False)
    return image,list(proof),{}

def retain_navigation(flow):
    scope=getattr(flow,'v2_form_scroll_scope',None)
    if not isinstance(scope,dict) or scope['identity']!=dict(flow.identity):return
    count=scope['notches']
    if not 4<=count<=24:return
    flow.v2_verified_form_scroll={'identity':dict(flow.identity),'notches':count}
    flow.log('actual_form_navigation_retained',down_notches=count,actual_fields_verified=True)

def return_to_form(flow,bound,image,began):
    previous=bound[1]
    from rating_reader import judgment_name
    rows=previous.get('rows',[])
    if (not getattr(flow,'v2_result_handoff',False) or previous.get('overall_only') is not True
        or not previous.get('rationale_required') or len(rows)!=1
        or {judgment_name(n) for n in rows[0].get('options',{})}!={'A','B','Both Good','Both Bad'}):return None
    plan=getattr(flow,'v2_verified_form_scroll',{})
    count=plan.get('notches',18) if plan.get('identity')==dict(flow.identity) else 18
    if not isinstance(count,int) or not 4<=count<=24:count=18
    # The caller has just verified the real header. Navigation is not a click
    # target and its old form coordinates are never used to fill this frame.
    moved=time.monotonic();flow.scroll_page(image,down=True,notches=count)
    image=flow.grab(flow.hwnd)[0];read_started=time.monotonic()
    from v2_form_binding import read
    screen=read(flow.detector,image,previous)
    elapsed=time.monotonic()-began
    flow.log('result_form_return_verified',down_notches=count,one_wheel_burst=True,
             navigation_seconds=read_started-moved,read_seconds=time.monotonic()-read_started,
             reuse_seconds=elapsed,old_coordinates_used=False,
             result_to_form_seconds=time.monotonic()-getattr(flow,'v2_result_handoff_at',began))
    return image,screen
