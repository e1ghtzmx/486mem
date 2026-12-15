"""Summarize interleaved live recall observations. No model or database access."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median


COMPONENTS = ('rewrite_request', 'query_encoding', 'weight_request', 'local_remainder')
METRICS = ('total', *COMPONENTS)
VARIANTS = ('indexed', 'compact')


def measure(row, metric):
    return row['total_ms'] if metric == 'total' else row['components_ms'][metric]


def timing(values):
    if not values:
        return {'n': 0}
    ordered = sorted(values)
    return dict(n=len(values), mean_ms=round(mean(values), 3), p50_ms=round(median(values), 3),
                p95_ms=round(ordered[ceil(.95 * len(values)) - 1], 3))


def retried(row):
    return any(n > 1 for n in Counter(a['stage'] for a in row['attempts']).values())


def used(row, metric):
    # A genuinely fast call can round to zero. Classify by the presence of a request.
    stage = {'rewrite_request': 'live_query', 'weight_request': 'live_weight'}.get(metric)
    return stage is None or any(a['stage'] == stage for a in row['attempts'])


def short(row):
    return {k: row[k] for k in ('case_id', 'task', 'round', 'position', 'variant')}


def full(row):
    return {**short(row), 'total_ms': row['total_ms'], 'components_ms': row['components_ms'],
            'local_detail_ms': row.get('local_detail_ms'), 'cpu_ms': row.get('cpu_ms'),
            'attempts': row['attempts'], 'fallback': row['fallback']}


def marginal(rows, metric):
    dist = timing([measure(r, metric) for r in rows])
    if rows:
        ordered = sorted(rows, key=lambda r: (measure(r, metric), r['round'], r['case_id']))
        at_p95 = ordered[ceil(.95 * len(rows)) - 1]
        dist['p95_observation'] = full(at_p95) if metric == 'total' else short(at_p95)
    return dist


def deltas(pairs):
    return {m: timing([measure(after, m) - measure(before, m) for before, after in pairs]) for m in METRICS}


def same(pair, fields):
    before, after = pair
    return all(before[k] and before[k] == after[k] for k in fields)


QUERY = ('literal_sha256', 'semantic_query_sha256')
CANDIDATE_IDS = ('lexical_ids_sha256', 'semantic_ids_sha256')
CANDIDATES = ('lexical_candidates_sha256', 'semantic_candidates_sha256')


def failure_sensitivity(samples, failed):
    """Include every worker trace in its original slot. Controller IPC/saves are outside worker timing."""
    extra = Counter()
    def slot(r):
        return r['round'], r['case_id'], r['variant']
    if {slot(r) for r in failed} - {slot(r) for r in samples}:
        raise ValueError('Unmatched failed request slot')
    for r in failed:
        extra[slot(r)] += r['total_ms']
    result = dict(failed_whole_requests=len(failed), slots_with_whole_request_retry=len(extra))
    summary = {}
    for v in VARIANTS:
        traces = [r for r in [*failed, *samples] if r['variant'] == v]
        attempts = [a for r in traces for a in r['attempts']]
        summary[v] = dict(worker_requests=len(traces), model_requests=len(attempts),
                          stages=dict(Counter(a['stage'] for a in attempts)),
                          invalid_model_responses=sum(not a['valid'] for a in attempts),
                          worker_fallbacks=sum(bool(r.get('fallback')) for r in traces),
                          input_tokens=sum(a['input_tokens'] for a in attempts),
                          output_tokens=sum(a['output_tokens'] for a in attempts))
    result['all_observed_traces_excluding_warmups'] = summary
    if failed:
        slot_times = {slot(r): r['total_ms'] + extra[slot(r)] for r in samples}
        result['accumulated_worker_ms_by_variant'] = {
            v: timing([t for (*_, key), t in slot_times.items() if key == v]) for v in VARIANTS}
        result['paired_accumulated_worker_ms'] = timing([
            t - slot_times[(rd, case, 'indexed')] for (rd, case, v), t in slot_times.items() if v == 'compact'])
        result['affected_slots'] = [dict(round=rd, case_id=case, variant=v, extra_ms=round(e, 3),
                                         slot_ms=round(slot_times[(rd, case, v)], 3))
                                    for (rd, case, v), e in extra.items()]
    return result


def analyze(samples, failed=()):
    lookup = defaultdict(dict)
    for row in samples:
        key, variant = (row['round'], row['case_id']), row['variant']
        if variant not in VARIANTS or variant in lookup[key]:
            raise ValueError(f'Unexpected or duplicate variant at {key}: {variant}')
        if any(not isfinite(measure(row, m)) for m in METRICS):
            raise ValueError(f'Non-finite timing at {key}')
        lookup[key][variant] = row
    rounds = {r: {key for n, key in lookup if n == r} for r in (1, 2)}
    if len(lookup) != 24 or len(rounds[1]) != 12 or rounds[1] != rounds[2]:
        raise ValueError('Expected the same 12 cases in each of two rounds')
    pairs = []
    for key, mapping in sorted(lookup.items()):
        if set(mapping) != set(VARIANTS):
            raise ValueError(f'Incomplete pair at {key}')
        before, after = (mapping[v] for v in VARIANTS)
        if {before['position'], after['position']} != {1, 2} or before['task'] != after['task']:
            raise ValueError(f'Unmatched task or order at {key}')
        pairs.append((before, after))
    # An identity subset need not have both arms of a case's crossover. Report that directly.
    def group(selected):
        positions = Counter(p[1]['position'] for p in selected)
        both = sum({p[1]['position'] for p in selected if p[1]['case_id'] == key} == {1, 2}
                   for key in rounds[1])
        return dict(n=len(selected), tasks=dict(Counter(p[0]['task'] for p in selected)),
                    compact_first=positions[1], compact_second=positions[2], cases_with_both_orders=both,
                    compact_minus_indexed=deltas(selected))

    marginal_stages = {}
    p95_pairs = {}
    for v in VARIANTS:
        rows = [r for r in samples if r['variant'] == v]
        metrics = {m: marginal(rows, m) for m in METRICS}
        for m in COMPONENTS:
            observed = [r for r in rows if used(r, m)]
            if len(observed) != len(rows):
                metrics[m + '_when_called'] = marginal(observed, m)
        extreme = metrics['total']['p95_observation']
        p95_pairs[v] = [full(lookup[(extreme['round'], extreme['case_id'])][version]) for version in VARIANTS]
        marginal_stages[v] = metrics

    groups = {'all': group(pairs)}
    for task in sorted({p[0]['task'] for p in pairs}):
        groups['task_' + task] = group([p for p in pairs if p[0]['task'] == task])
    for pos in (1, 2):
        groups[f'compact_position_{pos}'] = group([p for p in pairs if p[1]['position'] == pos])
    for label, mask in [('no_retry', (False, False)), ('only_indexed_retried', (True, False)),
                        ('only_compact_retried', (False, True)), ('both_retried', (True, True))]:
        groups[label] = group([p for p in pairs if tuple(map(retried, p)) == mask])

    filters = {'same_query': QUERY, 'same_candidate_ids': CANDIDATE_IDS,
               'same_query_and_candidate_ids': QUERY + CANDIDATE_IDS,
               'same_query_and_scored_candidates': QUERY + CANDIDATES,
               'same_returned_ids': ('returned_ids_sha256',)}
    for label, fields in filters.items():
        groups[label] = group([p for p in pairs if same(p, fields)])
    matched = [p for p in pairs if same(p, QUERY + CANDIDATES) and not any(map(retried, p))]
    groups['same_query_and_scored_candidates_no_retry'] = group(matched)
    def first_prompts(row):
        seen = {}
        for a in row['attempts']:
            seen.setdefault(a['stage'], a['messages_sha256'])
        return seen
    groups['same_query_scored_candidates_and_first_model_inputs_no_retry'] = group(
        [p for p in matched if first_prompts(p[0]) == first_prompts(p[1])])
    called = {m: timing([measure(b, m) - measure(a, m) for a, b in pairs if used(a, m) and used(b, m)])
              for m in COMPONENTS if any(not used(r, m) for r in samples)}
    return dict(method='Pair=case and round. Deltas=compact minus indexed, median P50, nearest-rank P95. '
                       'Marginal percentiles and percentiles of paired differences are distinct.',
                marginal_by_variant=marginal_stages, total_p95_pair_by_variant=p95_pairs,
                groups=groups, paired_when_both_called=called,
                whole_request_retries=failure_sensitivity(samples, failed),
                max_abs_component_sum_residual_ms=round(max(abs(r['total_ms']-sum(measure(r,m) for m in COMPONENTS))
                                                          for r in samples), 4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case', help='also include all four observed snapshots for this case')
    args = parser.parse_args()
    raw = json.loads(args.samples.read_text(encoding='utf-8'))
    report = analyze(raw['samples'], raw['failed_requests'])
    if args.case:
        report['case_snapshots'] = [full(r) for r in raw['samples'] if r['case_id'] == args.case]
        if not report['case_snapshots']:
            raise ValueError('Unknown case')
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(result + '\n', encoding='utf-8')
    else:
        print(result)
