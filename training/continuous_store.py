"""Transactional experience/archive for the continuous private training loop."""

import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np

from engine_probe import digest
from lookahead import TRAINING_BASES


def pack(value):
    return zlib.compress(json.dumps(value, separators=(',', ':'), allow_nan=False).encode(), 3)


def unpack(value):
    return json.loads(zlib.decompress(value))


def check_inheritable(old, config):
    """Raise ValueError unless an archive can be inherited by a run with this configuration."""
    problems = [
        f'{name} is {old.get(name)!r}, expected {config[name]!r}'
        for name in ('engine', 'bases')
        if old.get(name) != config[name]
    ]
    if old.get('schema') not in (1, 2, 3, 4):
        problems.append(f"schema {old.get('schema')!r} is not supported")
    if problems:
        raise ValueError('Inherited archive does not match this run: ' + '; '.join(problems))


class Store:
    def __init__(self, path, config, dataset=None):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value BLOB);
        CREATE TABLE IF NOT EXISTS legacy(id TEXT PRIMARY KEY, base TEXT, origin TEXT, payload BLOB);
        CREATE TABLE IF NOT EXISTS experience(id TEXT PRIMARY KEY, base TEXT, setup TEXT, candidate BLOB, payload BLOB);
        CREATE INDEX IF NOT EXISTS experience_base ON experience(base,setup);
        CREATE TABLE IF NOT EXISTS batches(cycle INTEGER, base TEXT, payload BLOB, done INTEGER DEFAULT 0, PRIMARY KEY(cycle,base));
        CREATE TABLE IF NOT EXISTS evaluations(cycle INTEGER, base TEXT, mode TEXT, payload BLOB, PRIMARY KEY(cycle,base,mode));
        CREATE TABLE IF NOT EXISTS setups(id TEXT PRIMARY KEY, base TEXT, payload BLOB);
        CREATE TABLE IF NOT EXISTS lessons(id TEXT PRIMARY KEY, payload BLOB);
        CREATE TABLE IF NOT EXISTS policy_rollouts(id TEXT PRIMARY KEY, payload BLOB);
        CREATE TABLE IF NOT EXISTS rounds(cycle INTEGER PRIMARY KEY, payload BLOB);
        ''')
        current = self.db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
        if current and unpack(current[0]) != config:
            raise ValueError('Resume configuration/engine/project changed; use a new output directory')
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('config',?)", (pack(config),))
            if dataset is not None:
                self.db.execute("INSERT OR IGNORE INTO meta VALUES('dataset',?)", (pack(dataset),))

    def close(self):
        self.db.close()

    def import_history(self, root, engine):
        counts = {'imported': 0, 'skipped_runs': 0, 'malformed': 0}
        if not root.is_dir():
            return counts
        for path in sorted(root.glob('*/summary.json')):
            try:
                manifest = json.loads(path.read_text())
            except (OSError, ValueError):
                counts['malformed'] += 1
                continue
            if not (
                manifest.get('status') == 'completed'
                and manifest.get('privileged') is True
                and manifest.get('split') == 'training'
                and manifest.get('engine') == engine
            ):
                counts['skipped_runs'] += 1
                continue
            for base in TRAINING_BASES:
                if base not in manifest.get('bases', {}):
                    continue
                folder = path.parent / base
                # Explicit schema families; never treat apparent native batch scores as labels.
                paths = [
                    src
                    for pattern in (
                        'best.json',
                        'games.json',
                        'parents.json',
                        'trials.json',
                        'trials.jsonl',
                        'exploration.jsonl',
                        'refinement.json',
                        'references.json',
                    )
                    for src in folder.rglob(pattern)
                ]
                for src in sorted(set(paths)):
                    try:
                        raw = (
                            [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
                            if src.suffix == '.jsonl'
                            else json.loads(src.read_text())
                        )
                        rows = raw if isinstance(raw, list) else [raw]
                    except (OSError, ValueError):
                        counts['malformed'] += 1
                        continue
                    with self.db:
                        for ix, row in enumerate(rows):
                            if not isinstance(row, dict):
                                continue
                            if isinstance(row.get('live'), dict):
                                row = dict(
                                    row['live'],
                                    privileged=row.get('privileged', row['live'].get('privileged', True)),
                                    historical_candidate={k: v for k, v in row.items() if k not in ('live', 'batch')},
                                )
                                if not row.get('actions') and row.get('valid') is False:
                                    row['actions'] = row['historical_candidate'].get('actions', [])
                            if (
                                row.get('privileged') is not True
                                or not isinstance(row.get('actions'), list)
                                or (
                                    row.get('valid') is not False
                                    and not all(type(row.get(k)) is int for k in ('stars', 'destruction', 'tick'))
                                )
                            ):
                                continue
                            origin = f'{src}:{ix}'
                            ident = digest(
                                [base, row.get('actions'), row.get('stars'), row.get('destruction'), row.get('tick')]
                            )
                            saved = dict(
                                row, legacy_evaluation=manifest.get('evaluation', 'unknown'), legacy_source=origin
                            )
                            n = self.db.execute(
                                'INSERT OR IGNORE INTO legacy VALUES(?,?,?,?)', (ident, base, origin, pack(saved))
                            ).rowcount
                            counts['imported'] += n
        return counts

    def inherit_training(self, source, config):
        """Copy training material only. Source DB remains untouched."""
        marker = self.db.execute("SELECT value FROM meta WHERE key='inherited'").fetchone()
        if marker:
            return unpack(marker[0])
        src = sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True)
        try:
            old = unpack(src.execute("SELECT value FROM meta WHERE key='config'").fetchone()[0])
            check_inheritable(old, config)
            counts = {}
            with self.db:
                for table in ('legacy', 'experience', 'setups'):
                    rows = src.execute(f'SELECT * FROM {table}')
                    n = 0
                    for row in rows:
                        if row[1] not in TRAINING_BASES:
                            raise ValueError('Non-training row in source archive')
                        n += self.db.execute(
                            f"INSERT OR IGNORE INTO {table} VALUES({','.join('?' for _ in row)})", row
                        ).rowcount
                    counts[table] = n
                n = 0
                for row in src.execute('SELECT * FROM lessons'):
                    if self.db.execute('SELECT 1 FROM experience WHERE id=?', (row[0],)).fetchone():
                        n += self.db.execute('INSERT OR IGNORE INTO lessons VALUES(?,?)', row).rowcount
                counts['lessons'] = n
                n = 0
                if old.get('schema') in (3, 4):
                    for row in src.execute('SELECT * FROM policy_rollouts'):
                        if self.db.execute('SELECT 1 FROM experience WHERE id=?', (row[0],)).fetchone():
                            n += self.db.execute('INSERT OR IGNORE INTO policy_rollouts VALUES(?,?)', row).rowcount
                counts['policy_rollouts'] = n
                self.db.execute("INSERT INTO meta VALUES('inherited',?)", (pack(counts),))
            return counts
        finally:
            src.close()

    def legacy(self, base):
        if base not in TRAINING_BASES:
            raise ValueError('Training only')
        for ident, raw in self.db.execute('SELECT id,payload FROM legacy WHERE base=?', (base,)):
            yield ident, unpack(raw)

    def get(self, ident):
        row = self.db.execute('SELECT payload FROM experience WHERE id=?', (ident,)).fetchone()
        return unpack(row[0]) if row else None

    def add(self, ident, base, setup, candidate, row):
        if base not in TRAINING_BASES:
            raise ValueError('Training experience only')
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO experience VALUES(?,?,?,?,?)', (ident, base, setup, pack(candidate), pack(row))
            )

    def experiences(self, base=None, setup=None):
        if base is not None and base not in TRAINING_BASES:
            raise ValueError('Training only')
        if base is None:
            query, args = 'SELECT id,base,setup,candidate,payload FROM experience', ()
        else:
            query, args = (
                'SELECT id,base,setup,candidate,payload FROM experience WHERE base=? AND setup=?',
                (base, setup),
            )
        for ident, row_base, row_setup, candidate, result in self.db.execute(query, args):
            yield ident, row_base, row_setup, unpack(candidate), unpack(result)

    def ranker_inputs(self):
        """(id, base, setup, features, result) for every experience row, in table order.

        Only the fields the linear rankers read are kept: 'features' and
        'public_features' of the candidate, 'valid', 'stars' and 'destruction'
        of the result. Experience rows are never changed or deleted, so each
        row is decoded once and later calls only read rows added since.
        """
        cache = self.__dict__.setdefault('_ranker_cache', dict(rowid=0, rows=[]))
        query = 'SELECT rowid,id,base,setup,candidate,payload FROM experience WHERE rowid>? ORDER BY rowid'
        for rowid, ident, base, setup, candidate, result in self.db.execute(query, (cache['rowid'],)):
            candidate, result = unpack(candidate), unpack(result)
            cache['rows'].append((
                ident, base, setup,
                # Arrays keep the memory small (about 20 MB for 12,600 rows of 192 values).
                {key: np.asarray(candidate[key]) for key in ('features', 'public_features') if key in candidate},
                {key: result[key] for key in ('valid', 'stars', 'destruction') if key in result},
            ))
            cache['rowid'] = rowid
        return list(cache['rows'])

    def strategic_ranker_inputs(self):
        """ranker_inputs() restricted to public strategy rows, like strategic_experiences()."""
        rows = [row for row in self.ranker_inputs() if row[0][:7].lower() == 'public-']
        if any(row[1] not in TRAINING_BASES for row in rows):
            raise ValueError('Non-training strategic experience')
        return rows

    def strategic_experiences(self):
        for ident, base, setup, candidate, result in self.db.execute(
            "SELECT id,base,setup,candidate,payload FROM experience WHERE id LIKE 'public-%'"
        ):
            if base not in TRAINING_BASES:
                raise ValueError('Non-training strategic experience')
            yield ident, base, setup, unpack(candidate), unpack(result)

    def batch(self, cycle, base):
        row = self.db.execute('SELECT payload,done FROM batches WHERE cycle=? AND base=?', (cycle, base)).fetchone()
        return (unpack(row[0]), bool(row[1])) if row else (None, False)

    def save_batch(self, cycle, base, plan, done=False):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO batches VALUES(?,?,?,?)', (cycle, base, pack(plan), int(done)))

    def evaluation(self, cycle, base, mode, value=None):
        if value is not None:
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO evaluations VALUES(?,?,?,?)', (cycle, base, mode, pack(value)))
            return value
        row = self.db.execute(
            'SELECT payload FROM evaluations WHERE cycle=? AND base=? AND mode=?', (cycle, base, mode)
        ).fetchone()
        return unpack(row[0]) if row else None

    def setup(self, ident, base, value):
        if base not in TRAINING_BASES:
            raise ValueError('Training only')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO setups VALUES(?,?,?)', (ident, base, pack(value)))

    def lesson(self, ident, value=None):
        if value is not None:
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO lessons VALUES(?,?)', (ident, pack(value)))
            return value
        row = self.db.execute('SELECT payload FROM lessons WHERE id=?', (ident,)).fetchone()
        return unpack(row[0]) if row else None

    def policy_rollout(self, ident, base=None, setup=None, candidate=None, game=None, trajectory=None):
        if trajectory is not None:
            if base not in TRAINING_BASES:
                raise ValueError('Training only')
            with self.db:
                self.db.execute(
                    'INSERT OR IGNORE INTO experience VALUES(?,?,?,?,?)',
                    (ident, base, setup, pack(candidate), pack(game)),
                )
                self.db.execute('INSERT OR IGNORE INTO policy_rollouts VALUES(?,?)', (ident, pack(trajectory)))
            return trajectory
        row = self.db.execute('SELECT payload FROM policy_rollouts WHERE id=?', (ident,)).fetchone()
        return unpack(row[0]) if row else None

    def reports(self):
        return [unpack(r[0]) for r in self.db.execute('SELECT payload FROM rounds ORDER BY cycle')]

    def report(self, cycle, value):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO rounds VALUES(?,?)', (cycle, pack(value)))
