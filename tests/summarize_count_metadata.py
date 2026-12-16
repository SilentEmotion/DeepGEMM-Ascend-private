"""Summarize the fixed EP64 metadata sample pool; this does not validate a run.

Input is metadata_per_core.csv from the aligned timer capture. Correctness,
send order, revision identity and ClockAlign evidence must be checked separately.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


METADATA_GOAL_US = 15.0
EXPECTED_KEYS = frozenset(
    (rank, sample, core)
    for rank in range(64) for sample in range(3) for core in range(32)
)


def describe(values):
    values = sorted(values)
    mean = statistics.mean(values)
    deviation = statistics.stdev(values)
    position = (len(values) - 1) * 0.95
    lower, upper = math.floor(position), math.ceil(position)
    return dict(
        count=len(values), mean=mean, median=statistics.median(values),
        min=values[0], max=values[-1],
        p95=values[lower] + (values[upper] - values[lower]) * (position - lower),
        standard_deviation=deviation, standard_deviation_ddof=1,
        coefficient_of_variation=deviation / mean,
    )


def summarize(rows):
    samples = {}
    for row in rows:
        identity = tuple(row[name] for name in ('rank', 'sample', 'core'))
        if any(isinstance(value, bool) or not isinstance(value, (str, int))
               for value in identity):
            raise ValueError(f'Noninteger rank/sample/core: {identity}')
        key = tuple(int(value) for value in identity)
        if key not in EXPECTED_KEYS or key in samples:
            raise ValueError(f'Unexpected or duplicate rank/sample/core: {key}')
        duration = float(row['duration_us'])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f'Invalid metadata duration at {key}')
        samples[key] = duration
    if samples.keys() != EXPECTED_KEYS:
        raise ValueError(f'Expected 6144 unique samples; received {len(samples)}')

    pooled = describe(samples.values())
    return dict(
        scope='Metadata statistics only; correctness, send order, identity and aligned release require separate evidence.',
        metadata_goal_us=METADATA_GOAL_US, metadata_goal_comparison='strictly less than',
        metadata_goal_met=pooled['mean'] < METADATA_GOAL_US,
        complete_sample_pool=True, aiv_metadata_us=pooled,
        per_rank_metadata_us=[
            dict(rank=rank, **describe(v for (r, _, _), v in samples.items() if r == rank))
            for rank in range(64)
        ],
        per_round_metadata_us=[
            dict(sample=sample, **describe(v for (_, s, _), v in samples.items() if s == sample))
            for sample in range(3)
        ],
        per_rank_per_round_metadata_us=[
            dict(rank=rank, sample=sample,
                 **describe(v for (r, s, _), v in samples.items() if r == rank and s == sample))
            for rank in range(64) for sample in range(3)
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = args.csv.read_bytes()
    report = summarize(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    report['input_sha256'] = hashlib.sha256(data).hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in (
        'metadata_goal_us', 'metadata_goal_met', 'complete_sample_pool',
        'aiv_metadata_us', 'input_sha256',
    )}))
    return 0 if report['metadata_goal_met'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
