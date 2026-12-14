"""Check the archive and optionally compare exhibits rebuilt from the saved inputs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADER = ['Results to reproduce', 'Data file', 'Code file', 'Expected output',
          'Run time on the specified computer']


def require(ok, detail):
    if not ok:
        raise SystemExit(detail)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify_files():
    entries = (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in entries:
        checksum, name = line.split('  ', 1)
        path = ROOT/name
        require(path.is_file(), 'Missing file: '+name)
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        require(checksum == actual, 'Checksum mismatch: '+name)
    print(f'Passed {len(entries)} SHA-256 checks.')
    header, *workflow = read_csv(ROOT/'workflow.csv')
    require(header == HEADER and len(workflow) == 25, 'Unexpected workflow header or row count.')
    outputs = set()
    for index, row in enumerate(workflow, 1):
        require(len(row) == 5 and all(row), f'Incomplete workflow row {index}.')
        for col in row[1:4]:
            for name in col.split(' | '):
                require((ROOT/name).exists(), f'Workflow row {index} cannot locate {name}.')
        outputs.update(row[3].split(' | '))
    for dirname, pattern, expected in [('exhibits/tables','*.csv',16),
                                       ('exhibits/plot_data','*.csv',6), ('figures','*.pdf',6)]:
        paths = list((ROOT/dirname).glob(pattern))
        require(len(paths) == expected, 'Unexpected file count in '+dirname)
        for path in paths:
            require(path.relative_to(ROOT).as_posix() in outputs, 'Unindexed file: '+path.name)
    print('All 25 workflow rows resolve to the archived files.')


def verify_coverage():
    results = ROOT/'results'
    cases = records(results/'data/solver_status.csv')
    require(len(cases) == 1399, 'Expected 1,399 primary search records.')
    active = {p.relative_to(results).as_posix() for p in (results/'certificates').glob('*/*.json.gz')}
    ordinary = {r['certificate'].replace('\\','/') for r in cases}
    diagnostics = {'certificates/diagnostics/'+r['case']+'.json.gz'
                   for r in records(results/'data/diagnostics.csv')}
    require(len(ordinary) == 1399 and len(diagnostics) == 30 and active == ordinary | diagnostics,
            'Certificate directory and case registries disagree.')
    require(all(r['status'] == 'certified' for r in cases), 'Uncertified case in solver_status.csv.')
    staff = records(results/'data/staff_bounds.csv')
    require({r['certificate'].replace('\\','/') for r in staff} == active,
            'Staffing bounds and certificate paths disagree.')
    print('Located 1,399 primary and 30 diagnostic certificates and their staffing bounds.')
    ow = records(results/'data/oneway_eval.csv')
    require(len(ow) == 2 and {r['policy_id'] for r in ow} == {'oneway-F2-k1-17-full', 'oneway-F2-k2-16-full'},
            'Expected both Section D.1 fixed-policy evaluations in oneway_eval.csv.')
    require(all(r['stable'] == 'True' for r in ow), 'Unstable policy in oneway_eval.csv.')
    print('Checked Section D.1 fixed-policy evaluations (k=(1,17) and k=(2,16) at p=(60,80)).')
    for case, count in [('des',270), ('des_extension_3',30), ('partial',60)]:
        runs = records(results/'sim/inputs'/case/'replications.csv')
        require(len({(r['case'],r['replication']) for r in runs}) == len(runs) == count,
                'Unexpected replication count for '+case)
    tags = ['S13','S14','S02','O02']
    for tag in tags:
        paired = records(results/'queue/results'/(tag+'.csv'))
        require(len(paired) == len({r['key'] for r in paired}) == 100, 'Unexpected pairs for '+tag)
    t = records(ROOT/'exhibits/tables/table_F1.csv')
    expected = {(tag, m) for tag in tags for m in ['virtual_pct','D','DE','X','J']}
    require(len(t) == 20 and {(r['case'],r['metric']) for r in t} == expected,
            'Table F.1 must cover both panels for all four policies.')
    print('Checked 360 prescribed-flow replications, 400 paired records and both Table F.1 panels.')


def compare_rebuild(folder):
    tolerance = 1e-9
    largest = 0.0
    for file in sorted((ROOT/'exhibits').rglob('*.csv')):
        name = file.relative_to(ROOT)
        original = read_csv(file)
        other = read_csv(folder/name)
        require(len(original) == len(other) and original[0] == other[0],
                f'Header or row count mismatch in {name}.')
        for i, (left, right) in enumerate(zip(original, other), 1):
            require(len(left) == len(right), f'{name} row {i} has different column counts.')
            for j, (a, b) in enumerate(zip(left, right), 1):
                if a == b:
                    continue
                try:
                    delta = abs(float(a) - float(b))
                except ValueError:
                    delta = math.inf
                require(math.isfinite(delta) and delta <= tolerance,
                        f'{name} row {i} column {j} differs: {a!r} / {b!r}')
                largest = max(largest, delta)
    ow_orig = read_csv(ROOT/'results/data/oneway_eval.csv')
    ow_rebuilt = read_csv(folder/'work/data/oneway_eval.csv')
    require(len(ow_orig) == len(ow_rebuilt) and ow_orig[0] == ow_rebuilt[0],
            'Header or row count mismatch in oneway_eval.csv.')
    for i, (left, right) in enumerate(zip(ow_orig, ow_rebuilt), 1):
        for j, (a, b) in enumerate(zip(left, right), 1):
            if a == b:
                continue
            try:
                delta = abs(float(a) - float(b))
            except ValueError:
                delta = math.inf
            require(math.isfinite(delta) and delta <= tolerance,
                    f'oneway_eval.csv row {i} column {j} differs: {a!r} / {b!r}')
            largest = max(largest, delta)
    for file in (ROOT/'figures').glob('*.pdf'):
        path = folder/'figures'/file.name
        require(path.is_file() and path.read_bytes().startswith(b'%PDF-'),
                'Missing or invalid PDF: '+file.name)
    print(f'Compared 22 exhibit CSVs and oneway_eval.csv. Maximum absolute difference {largest:.3g}. Found all six PDF headers.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuilt', type=Path, help='Output directory from exhibits or verify mode')
    args = parser.parse_args()
    verify_files()
    verify_coverage()
    if args.rebuilt:
        compare_rebuild(args.rebuilt)
    print('For a full rational replay, run code/reproduce.py --mode verify.')
