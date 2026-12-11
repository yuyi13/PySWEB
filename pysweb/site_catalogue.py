"""
Script: site_catalogue.py
Objective: Merge the frozen Landsat scene catalogues of one site into one catalogue without changing scene records, so that separately downloaded missions enter the site workflow without a new download.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-12-11
Last updated: 2026-12-11
Inputs: Source catalogues of one site, the download receipts beside their scene files, and the site plan (command line).
Outputs: One merged catalogue with the query of the site plan, the stated grid template and the checksums of its sources.
Usage: python -m pysweb.site_catalogue merge --plan site.json --source A.json --source B.json --output merged.json --template scene.tif
Dependencies: pysweb; no Earth Engine and no network.
Notes: This code lives outside pysweb/site_sources.py on purpose. The acquisition receipts of the site workflow (cached_step) include the checksum of that file, so any edit there makes every site download its reference, meteorology and soil inputs again.
"""
from pathlib import Path
from datetime import date, datetime, timezone, timedelta
import argparse
import json
import os
import tempfile

from pysweb.io.provenance import atomic_json, read_hashed_json


def _catalogue_query(centre, wrs, sensors, start, run_end):
    return dict(centre=list(centre), wrs=list(wrs), sensors=list(sensors), start=start,
                end_exclusive=(datetime.fromisoformat(run_end) + timedelta(days=1)).date().isoformat(),
                processing_level='L2SP')


def _save_merged_catalogue(output, catalogue):
    # Publish a complete file only if the name is still free. A concurrent
    # merge must compare with the winner, just like a later invocation.
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            candidate = Path(directory) / output.name
            atomic_json(candidate, {**catalogue, 'merged_at': datetime.now(timezone.utc).isoformat()})
            try:
                os.link(candidate, output)
                return
            except FileExistsError:
                pass
    try:
        existing = json.loads(output.read_text())
    except ValueError as error:
        raise ValueError('Existing merged catalogue differs') from error
    if isinstance(existing, dict):
        existing.pop('merged_at', None)
    if existing != catalogue:
        raise ValueError('Existing merged catalogue differs')


def merge_catalogues(sources, output, *, identity, centre, wrs, sensors, start, run_end,
                     extent, template_file, sensor_windows=None, required_years=None, accepted_identities=()):
    """Freeze existing site downloads in one catalogue without changing scene records.

    A source whose ``identity`` differs from ``identity`` stops the merge unless the caller lists that
    spelling in ``accepted_identities``: older catalogues write the same site in another notation.
    """
    from pysweb.io.acquisition import _gap_mask_receipt, _landsat_receipt

    output = Path(output)
    query = _catalogue_query(centre, wrs, sensors, start, run_end)
    windows = {key: list(bounds) for key, bounds in (sensor_windows or {}).items()}
    required = {'scene_id', 'product_id', 'sensor', 'date', 'path', 'row', 'cloud_cover', 'file'}
    ids, files, stems = set(), set(), set()
    accepted = {identity, *accepted_identities}
    scenes, provenance = [], []
    for path in map(Path, sources):
        source, source_sha256 = read_hashed_json(path)
        if source.get('identity', identity) not in accepted:
            raise ValueError(f'Site identity differs in {path}')
        records = source['scenes']
        taken = 0
        for record in records:
            missing = required.difference(record)
            if missing:
                raise ValueError(f'{path} scene {record.get("scene_id", record.get("file"))} lacks {sorted(missing)}')
            scene_id, file = record['scene_id'], record['file']
            if [record['path'], record['row']] != query['wrs']:
                raise ValueError(f'WRS path/row differs for {scene_id} in {path}')
            sensor, day = record['sensor'], record['date']
            if sensor not in query['sensors'] or not start <= day <= run_end:
                continue
            if sensor in windows and not windows[sensor][0] <= day <= windows[sensor][1]:
                continue
            stem = Path(file).stem
            if scene_id in ids or file in files or stem in stems:
                raise ValueError(f'Duplicate scene ID, file or stem for {scene_id} at {file}')
            if sensor == 'LE07' and not record.get('gap_mask_file'):
                raise ValueError(f'Missing gap_mask_file for {scene_id}')
            receipt = _landsat_receipt(record, extent, verify_checksum=False)
            if sensor == 'LE07':
                # The mask needs the contract of its own download, or the acquisition would fetch it again.
                try:
                    _gap_mask_receipt(record, receipt, extent, verify_checksum=False)
                except ValueError as error:
                    raise ValueError(f'{error} (gap mask of {scene_id})') from error
            ids.add(scene_id)
            files.add(file)
            stems.add(stem)
            scenes.append(record)
            taken += 1
        entry = dict(path=str(path), sha256=source_sha256, scenes_total=len(records), scenes_taken=taken)
        if source.get('identity', identity) != identity:
            # The accepted other spelling stays on record with its source.
            entry['identity'] = source['identity']
        ledger = path.with_name(path.stem + '_downloads.json')
        if ledger.is_file():
            status, ledger_sha256 = read_hashed_json(ledger)
            entry.update(ledger=str(ledger), ledger_sha256=ledger_sha256,
                         ledger_complete=status.get('complete', False))
        provenance.append(entry)
    if not scenes:
        raise ValueError(f'No scenes remain for {output}')
    if required_years is not None:
        first, last = required_years
        missing = set(range(first, last + 1)).difference(int(row['date'][:4]) for row in scenes)
        if missing:
            raise ValueError(f'{output} has no scenes for required years {sorted(missing)}')
    if str(template_file) not in files:
        raise ValueError(f'Template {template_file} is absent from {output}')
    scenes.sort(key=lambda row: (row['date'], row['cloud_cover'], row['scene_id']))
    catalogue = dict(identity=identity, query=query, template_file=str(template_file),
                     scenes=scenes, sources=provenance)
    if sensor_windows is not None:
        catalogue['sensor_windows'] = windows
    _save_merged_catalogue(output, catalogue)
    return output


def main(argv=None):
    from pysweb.site_workflow import load_plan

    parser = argparse.ArgumentParser(description='Merge local Landsat scene catalogues.')
    merge = parser.add_subparsers(dest='command', required=True).add_parser('merge')
    merge.add_argument('--plan', required=True)
    merge.add_argument('--source', action='append', required=True)
    merge.add_argument('--output', required=True)
    merge.add_argument('--template', required=True)
    merge.add_argument('--sensor-window', action='append', metavar='SENSOR=FIRST:LAST')
    merge.add_argument('--required-years', metavar='FIRST:LAST')
    merge.add_argument('--accept-identity', action='append', default=[], metavar='TEXT',
                       help='Other spelling of the site identity found in an older source catalogue')
    args = parser.parse_args(argv)
    windows = {}
    years = None
    try:
        for spec in args.sensor_window or []:
            sensor, bounds = spec.split('=')
            first, last = map(date.fromisoformat, bounds.split(':'))
            if not sensor or sensor in windows or first > last:
                raise ValueError(f'Invalid sensor window {spec}')
            windows[sensor] = [first.isoformat(), last.isoformat()]
        if args.required_years:
            first, last = map(int, args.required_years.split(':'))
            if first > last:
                raise ValueError('Required years must be in chronological order')
            years = (first, last)
    except ValueError as error:
        parser.error(str(error))
    plan = load_plan(args.plan)
    cfg = plan['config_values']
    merge_catalogues(args.source, args.output, identity=plan['site_key'], centre=cfg['run']['center'],
                     wrs=cfg['landsat']['wrs'], sensors=cfg['run']['sensors'],
                     start=plan.get('catalogue_start', '2013-03-18'), run_end=cfg['run']['end'],
                     extent=cfg['forcing']['retrieval']['acquisition_extent'], template_file=args.template,
                     sensor_windows=windows or None, required_years=years,
                     accepted_identities=args.accept_identity)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
