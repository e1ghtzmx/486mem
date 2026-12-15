"""Profile on-disk record_event writes and isolated indexing on the same load-test corpus."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch


def secondary_index(db):
    return db.execute("SELECT name FROM sqlite_master WHERE tbl_name='lexical_postings' "
                      "AND type='index' AND sql IS NOT NULL").fetchone()


def index_cpu(lexical_index, corpus, scope):
    from memory_framework.store import SCHEMA
    trials = {True: [], False: []}
    # Alternating order and process CPU isolate B-tree maintenance from disk commit latency.
    for secondary in (True, False, False, True, True, False):
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript(SCHEMA)
            lexical_index.install(db)
            if not secondary:
                db.execute('DROP INDEX ' + secondary_index(db)[0])
            db.execute('BEGIN')
            start = process_time_ns()
            for key, when, text in corpus:
                lexical_index.index_event(db, scope, key, 'user_message', when, text)
            trials[secondary].append(round((process_time_ns() - start) / 1e6, 2))
    return {('normal' if key else 'without_postings_secondary'): {'samples_ms': values, 'median_ms': median(values)}
            for key, values in trials.items()}


def run(framework_root, blocks, cpu_only):
    sys.path.insert(0, str(framework_root.resolve()))
    from examples.exact_index_load import archives
    from examples.formal_recall_benchmark import fixture
    from memory_framework import lexical_index, MemoryStore, Scope

    scope = Scope('load', '486mem', 'synthetic', 'archive')
    corpus = list(archives(fixture()[0], blocks))
    tokenizer = lexical_index._tokens
    result = {'rows': len(corpus), 'sqlite': sqlite3.sqlite_version,
              'index_only_cpu': index_cpu(lexical_index, corpus, scope.key)}
    if cpu_only:
        return result
    result['trials'] = {}
    for variant in ('normal', 'without_postings_secondary'):
        elapsed = Counter()
        def measure(name, f, *args):
            start = perf_counter_ns()
            try:
                return f(*args)
            finally:
                elapsed[name] += perf_counter_ns() - start

        class TimedConnection(sqlite3.Connection):
            def execute(self, statement, parameters=()):
                if statement.startswith('INSERT INTO lexical_postings'):
                    return measure('posting_write', super().execute, statement, parameters)
                return super().execute(statement, parameters)

            def executemany(self, statement, parameters):
                if statement.startswith('INSERT INTO lexical_postings'):
                    return measure('posting_write', super().executemany, statement, parameters)
                return super().executemany(statement, parameters)

            def __exit__(self, *args):
                return measure('transaction_exit', super().__exit__, *args)

        original_connect = sqlite3.connect
        def connect(*args, **kwargs):
            return original_connect(*args, factory=TimedConnection, **kwargs)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.sqlite'
            store = MemoryStore(path)
            with closing(sqlite3.connect(path)) as db:
                if variant == 'without_postings_secondary':
                    db.execute('DROP INDEX ' + secondary_index(db)[0])
            with patch.object(sqlite3, 'connect', connect), patch.object(lexical_index, '_tokens',
                    lambda text: measure('tokenizer', tokenizer, text)):
                start = perf_counter_ns()
                for key, when, text in corpus:
                    store.record_event(scope, event_id=key, occurred_at=when, text=text, kind='user_message')
                elapsed['total'] = perf_counter_ns() - start
            with closing(sqlite3.connect(path)) as db:
                n = db.execute('SELECT count(*) FROM lexical_postings').fetchone()[0]
                size = path.stat().st_size
                secondary = secondary_index(db)
                occupied = (db.execute('PRAGMA page_count').fetchone()[0] -
                            db.execute('PRAGMA freelist_count').fetchone()[0]) * db.execute('PRAGMA page_size').fetchone()[0]
            times = {k + '_ms': round(v / 1e6, 2) for k, v in elapsed.items()}
            times['other_ms'] = round((elapsed['total']-elapsed['posting_write']-elapsed['transaction_exit']-elapsed['tokenizer']) / 1e6, 2)
            result['trials'][variant] = dict(**times, postings=n, secondary=secondary[0] if secondary else None,
                                             occupied_bytes=occupied, file_bytes=size)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--framework-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--blocks', type=int, default=12, help='48 original records per block')
    p.add_argument('--out', type=Path)
    p.add_argument('--cpu-only', action='store_true', help='append only the isolated CPU trials to an existing report')
    a = p.parse_args()
    report = run(a.framework_root, a.blocks, a.cpu_only)
    if a.cpu_only and a.out and a.out.exists():
        previous = json.loads(a.out.read_text(encoding='utf-8'))
        if (previous['rows'], previous['sqlite']) != (report['rows'], report['sqlite']):
            raise ValueError('Reference report has a different corpus size or SQLite version')
        report = {**previous, **report}
    payload = json.dumps(report, indent=2)
    if a.out:
        a.out.write_text(payload + '\n', encoding='utf-8')
    print(payload)
