"""Optional v2 wording guidance; facts and choice remain audio-bound."""
import json
from pathlib import Path
def guidance():
    config=json.loads((Path(__file__).resolve().parent/'assets/task_type_snapshots/overall_v2_rationale_rules.json').read_text(encoding='utf-8'))
    return " V2 wording suggestions, never audio evidence: "+json.dumps(config,ensure_ascii=False)
