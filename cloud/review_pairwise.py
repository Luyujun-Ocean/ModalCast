"""Daily paired-score helpers for seed means and dependent regional averages."""
import numpy as np


def mean_seed_brier(probabilities, observations):
    p=np.asarray(probabilities,dtype=float)
    y=np.asarray(observations,dtype=float)
    if p.ndim != y.ndim+1 or p.shape[1:] != y.shape or not len(p):
        raise ValueError('expected one seed axis before the common observation axes')
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('paired probabilities and observations must be finite')
    return np.mean((p-y[None])**2,axis=0)


def equal_region_daily_difference(regional, regions):
    if set(regional) != set(regions):
        raise ValueError('all expected regions are required for the aggregate comparison')
    aligned={};common=None
    for region in regions:
        dates=np.asarray(regional[region]['dates'],dtype='datetime64[D]')
        delta=np.asarray(regional[region]['delta'],dtype=float)
        if dates.ndim!=1 or delta.shape!=dates.shape or not np.isfinite(delta).all() or np.isnat(dates).any():
            raise ValueError('each region needs a finite paired daily difference series')
        ordered,ix=np.unique(dates,return_index=True)
        if len(ordered)!=len(dates):
            raise ValueError('duplicate issue dates cannot be treated as independent dates')
        aligned[region]=(ordered,delta[ix])
        common=ordered if common is None else np.intersect1d(common,ordered)
    if not len(common) or (len(common)>1 and not np.all(np.diff(common)==np.timedelta64(1,'D'))):
        raise ValueError('day-based bootstrap requires a nonempty common daily grid')
    values=[delta[np.searchsorted(dates,common)] for dates,delta in aligned.values()]
    # Resampling this series is equivalent to resampling all regions together.
    return common,np.mean(values,axis=0)
