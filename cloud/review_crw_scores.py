"""Aggregate CRW verification scores without pooling neural-seed probabilities."""
from collections import defaultdict
import math
import statistics


def aggregate_brier_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['lead'], row['lag'], row['model'])].append(row)
    result = []
    for (lead, lag, model), records in sorted(groups.items()):
        repeats = defaultdict(dict)
        cases = {}
        for row in records:
            seed, year = row.get('seed'), row['year']
            if year in repeats[seed]:
                raise ValueError('duplicate seed/year score')
            n, events, ref = row['n'], row['events'], row['climatology_brier']
            if n <= 0 or not 0 <= events <= n or not math.isfinite(ref) or ref < 0:
                raise ValueError('invalid verification counts or reference score')
            if not math.isfinite(row['brier']) or row['brier'] < 0:
                raise ValueError('invalid Brier score')
            if year in cases:
                old = cases[year]
                if old[:2] != (n, events) or not math.isclose(old[2], ref, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError('seeds must share cases and climatological reference')
            cases[year] = (n, events, ref)
            repeats[seed][year] = row
        if any(set(scores) != set(cases) for scores in repeats.values()):
            raise ValueError('all seeds must cover the same verification years')
        if None in repeats and len(repeats) != 1:
            raise ValueError('fixed references cannot be mixed with neural seeds')
        n = sum(count for count, _, _ in cases.values())
        ref = sum(count * value for count, _, value in cases.values()) / n
        scores = [sum(row['n'] * row['brier'] for row in scores.values()) / n
                  for scores in repeats.values()]
        bs = statistics.mean(scores)
        seeds = sorted(seed for seed in repeats if seed is not None)
        result.append(dict(lead=int(lead), lag=int(lag), model=model, n=int(n),
            events=int(sum(events for _, events, _ in cases.values())),
            event_rate=sum(events for _, events, _ in cases.values()) / n,
            brier=bs, bss=1 - bs / ref if ref > 0 else None, climatology_brier=ref,
            seeds=seeds, n_seeds=len(seeds) if seeds else None,
            n_forecast_replicates=len(scores),
            seed_brier_sd=statistics.stdev(scores) if len(scores) > 1 else None))
    return result
