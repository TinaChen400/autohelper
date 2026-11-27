"""Preprocessing and conservative, attribute-specific diagnostic gates."""
import numpy as np


def normalize_delivery(audio, target_rms=.05):
    """Remove global gain only; preserve within-recording prosody and pauses.

    This is not speech detection and must not normalize silence into speech.
    """
    y=np.asarray(audio,dtype=np.float32)
    if y.ndim!=1 or len(y)<16000 or not np.isfinite(y).all():
        raise ValueError('Invalid mono recording')
    rms=float(np.sqrt(np.mean(y.astype(np.float64)**2)))
    if rms<1e-4:raise ValueError('Insufficient signal; speech not established')
    return (y*(target_rms/rms)).astype(np.float32)


def partition_bounds(length,parts):
    """Disjoint exhaustive partitions, with explicit time bounds for evidence."""
    if parts<1 or length//parts<16000:raise ValueError('Windows too short')
    edges=np.linspace(0,length,parts+1,dtype=int)
    return [(int(a),int(b)) for a,b in zip(edges,edges[1:])]


def attribute_gate(deltas,*,independent_gold_validated=False):
    x=np.asarray(deltas,dtype=float)
    finite=bool(x.size and np.isfinite(x).all())
    stable=bool(finite and (np.all(x>0) or np.all(x<0)))
    # Direction consistency is necessary, never sufficient to grant authority.
    return {'direction_consistent':stable,
            'qualified_for_automatic_preference':bool(stable and independent_gold_validated),
            'preference':('A' if np.all(x>0) else 'B') if stable and independent_gold_validated else 'Unknown',
            'reason':'Independent labeled validation missing' if not independent_gold_validated else 'Stability check'}
