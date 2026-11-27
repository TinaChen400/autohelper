"""Descriptive window stability, never a calibrated answer probability."""
import numpy as np


def audit(evidence,names):
    rng=np.random.default_rng(4212);roles=[];samples=[]
    for role,name in enumerate(names,1):
        arrays=[]
        for side in ('A','B'):
            values=[w['reference_cosines'][role-1] for w in evidence['conversations'][side]['windows']
                    if w['closest_reference']==role]
            # Adjacent 2s windows overlap by 1s. Thin before descriptive
            # resampling, retaining the limitation that windows are correlated.
            arrays.append(np.asarray(values[::2],dtype=float))
        if any(len(v)<3 for v in arrays):
            roles.append({'speaker':name,'state':'insufficient_windows'});continue
        a,b=arrays
        delta=np.median(rng.choice(a,(500,len(a)),replace=True),axis=1)-np.median(rng.choice(b,(500,len(b)),replace=True),axis=1)
        low,high=np.quantile(delta,[.025,.975]);samples.append(delta)
        roles.append({'speaker':name,'thinned_windows':[len(a),len(b)],
            'difference':float(np.median(a)-np.median(b)),
            'resampled_interval':[float(low),float(high)],'stable_direction':'A' if low>0 else 'B' if high<0 else 'uncertain'})
    interval=np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist() if len(samples)==len(names) else None
    return {'roles':roles,'mean_difference_resampled_interval':interval,
        'scope':'descriptive_sensitivity_of_estimated_role_window_cosines',
        'is_answer_accuracy_probability':False,
        'limitations':'Role assignment and overlapping windows are correlated estimates. No human reference labels used.'}
