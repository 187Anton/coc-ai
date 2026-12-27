"""Checks before a continuous run starts, resumes or inherits an archive. Nothing is written here."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

from continuous_store import check_inheritable, unpack
from multi_data import GROUPS, ROOT, base_name, inspect_dataset

BASES_FOLDER = ROOT / 'data/bases'
OFFSET = 3  # editor cell 0 is engine cell 3


class PreflightError(ValueError):
    pass


def bases_of(group):
    return {base_name(number) for number in GROUPS[group]}


def experience_setups(path, base):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        return {row[0] for row in db.execute('SELECT DISTINCT setup FROM experience WHERE base=?', (base,))}


def read_archive(path):
    """Read the metadata, the bases per table, the archived setups and the number of completed rounds."""
    if not path.is_file():
        raise PreflightError(f'No training archive at {path}')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            meta = {key: unpack(value) for key, value in db.execute('SELECT key,value FROM meta')}
            tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            bases = {
                table: {row[0] for row in db.execute(f'SELECT DISTINCT base FROM {table}')}
                for table in ('legacy', 'experience', 'setups', 'batches', 'evaluations')
                if table in tables
            }
            setups = [(base, unpack(value)) for base, value in db.execute('SELECT base,payload FROM setups')]
            rounds = db.execute('SELECT COUNT(*) FROM rounds').fetchone()[0]
    except Exception as error:
        raise PreflightError(f'Cannot read the training archive {path}: {error}') from error
    if 'config' not in meta:
        raise PreflightError(f'{path} contains no run configuration and cannot be resumed or inherited')
    return SimpleNamespace(meta=meta, bases=bases, setups=setups, rounds=rounds)


def check_split(path, bases):
    for table, names in bases.items():
        allowed = bases_of('validation' if table == 'evaluations' else 'training')
        # Batches of the strategy stage are stored as "strategy:<base>".
        wrong = {name.split(':')[-1] for name in names} - allowed
        if wrong:
            raise PreflightError(
                f'{path}: table {table} contains bases of another group: {sorted(wrong)}. Do not use this archive'
            )


def layout_of(setup):
    return sorted((item['name'], item['x'] - OFFSET, item['y'] - OFFSET) for item in setup['scene']['objects'])


def current_layout(entry):
    items = json.loads((BASES_FOLDER / entry['file']).read_bytes())['layout']['boards'][0]['items']
    return sorted((item['key'], item['x'], item['y']) for item in items)


def check_contents(path, archive, dataset, names):
    """Compare the archived layouts with the current files of these bases."""
    saved = archive.meta.get('dataset')
    if saved is None:
        # Archives from earlier versions: the engine setups still contain every object position.
        changed = {
            base for base, setup in archive.setups if base in names and layout_of(setup) != current_layout(dataset[base])
        }
        print(f'Note: {path} has no dataset fingerprint. Checked the layouts in its setups instead')
    else:
        fields = ('group', 'content', 'geometry', 'walls')
        changed = {
            name for name in names if any(saved.get(name, {}).get(key) != dataset[name][key] for key in fields)
        }
    if changed:
        raise PreflightError(
            f'{path} was created with other versions of {sorted(changed)}. '
            'Restore these files or start a new run without this archive'
        )


def check_resume(path, config, dataset):
    archive = read_archive(path)
    saved = archive.meta['config']
    different = [name for name in sorted(saved.keys() | config.keys()) if saved.get(name) != config.get(name)]
    if different:
        details = ', '.join(f'{name} (saved {saved.get(name)!r}, now {config.get(name)!r})' for name in different)
        raise PreflightError(
            f'Cannot resume {path}: {details}. Use the original settings and revisions, '
            'or start a new run with --from-run and a new --out directory'
        )
    check_split(path, archive.bases)
    names = set.union(*map(bases_of, ('training', 'validation', 'test')))
    check_contents(path, archive, dataset, names)
    return archive


def check_inheritance(source, config, dataset):
    path = source / 'experience.sqlite'
    archive = read_archive(path)
    try:
        check_inheritable(archive.meta['config'], config)
    except ValueError as error:
        raise PreflightError(f'{path}: {error}') from error
    check_split(path, archive.bases)
    check_contents(path, archive, dataset, bases_of('training'))
    try:
        rounds = json.loads((source / 'report.json').read_text())
    except (OSError, ValueError) as error:
        raise PreflightError(f'{source} has no readable report.json. Complete a round there first') from error
    if not rounds:
        raise PreflightError(f'{source} has no completed round to inherit')


def check_history(root, engine):
    """Earlier searches provide command sequences only, so their manifests have to name training bases."""
    for path in sorted(root.glob('*/summary.json')) if root.is_dir() else []:
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # reported as malformed by the import
        if (
            manifest.get('status') == 'completed'
            and manifest.get('privileged') is True
            and manifest.get('split') == 'training'
            and manifest.get('engine') == engine
        ):
            wrong = set(manifest.get('bases', ())) - bases_of('training')
            if wrong:
                raise PreflightError(
                    f'{path} is marked as training but contains {sorted(wrong)}. '
                    'Move this run out of the --history directory'
                )


def check_run(args, config):
    """Check dataset and archives.

    Returns the dataset fingerprint stored with the run and the archives whose results are reused."""
    try:
        dataset = inspect_dataset(BASES_FOLDER)
    except ValueError as error:
        raise PreflightError(f'Dataset check failed. {error}') from error
    archives = []
    imported = False  # a resumed run no longer needs its sources once everything has been copied
    if args.resume:
        own = args.out / 'experience.sqlite'
        archive = check_resume(own, config, dataset)
        archives.append(own)
        if args.from_run:
            imported = 'inherited' in archive.meta and (args.out / 'policy_initial.pt').is_file()
        else:
            imported = archive.rounds > 0
    elif args.out.exists():
        raise PreflightError(f'{args.out} already exists. Choose a new --out directory or add --resume')
    if args.from_run and not imported:
        check_inheritance(args.from_run, config, dataset)
        archives.append(args.from_run / 'experience.sqlite')
    elif not imported:
        check_history(args.history, config['engine'])
    print(
        'Dataset check passed:',
        ', '.join(f'{len(numbers)} {group}' for group, numbers in GROUPS.items()),
        'bases without shared layouts',
        flush=True,
    )
    return dataset, archives
