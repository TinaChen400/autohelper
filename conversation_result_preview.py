"""Text for the persistent current-question rationale preview."""

def rationale_preview(result):
    required=result.get('task_profile',{}).get('required_answers',list(result.get('judgments',{})))
    if 'overall' not in required:return '本题无需填写 rationale。'
    if result.get('task_profile',{}).get('rationale_required') is False:return '本题无需填写 rationale。'
    for name in ('five_field_review','overall_delivery_review'):
        review=result.get(name) or {}
        text=review.get('text')
        if review.get('state') in ('ready','candidate_ready') and isinstance(text,str) and text.strip():
            return '本题 rationale（评分理由）：\n'+text.strip()
    return '本题 rationale：尚未生成通过核验的理由。'
