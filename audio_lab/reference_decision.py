"""Reference schema and explicitly tentative similarity-based conclusions."""
import json
import math


def reference_names(folder):
    path=folder/'task_variant.json'
    names=json.loads(path.read_text(encoding='utf-8')).get('reference_required') if path.exists() else None
    if names is None:names=['Reference1','Reference2']
    if names not in (['Reference1'],['Reference1','Reference2']):
        raise ValueError('Invalid reference speaker schema')
    return tuple(names)


def similarity_inference(evidence,names):
    comparisons=[]
    for name in names:
        key='speaker_'+name.removeprefix('Reference')
        pair=[]
        for side in ('A','B'):
            row=evidence.get('conversations',{}).get(side,{}).get('summary',{}).get(key,{})
            value=row.get('median')
            if row.get('windows',0)<3 or not isinstance(value,(float,int)) or not math.isfinite(value):
                return {'judgment':'Unknown','reason':'insufficient_voiced_windows'}
            pair.append(float(value))
        comparisons.append({'speaker':key,'A':pair[0],'B':pair[1],'difference':pair[0]-pair[1]})
    delta=sum(row['difference'] for row in comparisons)/len(comparisons)
    return {'judgment':'A' if delta>1e-6 else 'B' if delta< -1e-6 else 'Unknown',
            'mean_difference':delta,'roles':comparisons,'confidence':'tentative',
            'limitations':'Cosine differences are supporting evidence, not calibrated identity probabilities.'}
