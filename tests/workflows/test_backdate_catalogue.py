"""
Script: test_backdate_catalogue.py
Objective: Verify offline catalogue merging, grid selection and acquisition of existing site scenes.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-12-11
Last updated: 2026-12-11
Inputs: Synthetic Landsat rasters, hand-written native receipts and site plans.
Outputs: Assertions on catalogue identity, file integrity, ledger publication and CLI behaviour.
Usage: python -m pytest tests/workflows/test_backdate_catalogue.py
Dependencies: pytest, numpy, rasterio, pysweb
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import rasterio

from pysweb.io import acquisition
from pysweb.io.provenance import sha256
from pysweb import site_sources, site_workflow
from pysweb.site_catalogue import merge_catalogues
from pysweb.site_sources import ensure_catalogue
from pysweb.site_workflow import load_plan


EXTENT = [147, -36, 148, -35]
SENSORS = ['LT05', 'LE07', 'LC08', 'LC09']
WINDOWS = {'LE07': ['2018-01-01', '2019-12-31']}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data))


def receipt_path(file):
    return Path(str(file) + '.native.json')


def raster(file, bands):
    with rasterio.open(file, 'w', driver='GTiff', width=2, height=2, count=len(bands),
                       dtype='uint16', crs='EPSG:32755',
                       transform=rasterio.Affine(30, 0, 500000, 0, -30, 6100000)) as dst:
        dst.descriptions = tuple(bands)
        dst.write(np.ones((len(bands), 2, 2), dtype='uint16'))


def scene(folder, name, sensor, day, cloud):
    file = str(folder / (name + '.tif'))
    record = dict(scene_id=name, product_id=name + '-L2SP', sensor=sensor, date=day,
                  path=92, row=84, cloud_cover=cloud, file=file, source_catalogue={'original': name})
    if sensor == 'LE07':
        gap = str(folder / (name + '-gap.tif'))
        record['gap_mask_file'] = gap
        masks = ['scan_gap_candidate', 'source_footprint']
        raster(gap, masks)
        source = dict(scene_id=name, recipe='source optical mask absence within original footprint',
                      source_projection={'crs': 'EPSG:32755'})
        write(receipt_path(gap), dict(sha256=sha256(gap), contract=dict(source=source, extent=EXTENT, bands=masks)))
    bands = (['ST_B6', 'SR_B3', 'SR_B4'] if sensor in ('LT05', 'LE07') else ['ST_B10', 'SR_B4', 'SR_B5'])
    bands += ['QA_PIXEL', 'QA_RADSAT', 'ST_QA']
    raster(file, bands)
    write(receipt_path(file), dict(sha256=sha256(file), contract=dict(
        source={**record, 'live_metadata': {'LANDSAT_PRODUCT_ID': record['product_id']}},
        extent=EXTENT, bands=bands), native_projection={'crs': 'EPSG:32755'}))
    return record


@pytest.fixture
def catalogues(tmp_path):
    groups = [
        [('last', 'LC09', '2021-12-31', 2), ('template', 'LC08', '2020-07-01', 1),
         ('cloudy', 'LC08', '2020-07-01', 4), ('another', 'LC08', '2020-07-01', 1),
         ('late', 'LC09', '2022-01-01', 1)],
        [('first', 'LT05', '2000-01-01', 2), ('early', 'LT05', '1999-12-31', 0)],
        [('window-end', 'LE07', '2019-12-31', 2), ('window-start', 'LE07', '2018-01-01', 0),
         ('outside', 'LE07', '2020-01-01', 0)]]
    sources = []
    for mission, group in zip(('modern', 'tm', 'etm'), groups):
        folder = tmp_path / mission
        folder.mkdir()
        path = folder / 'catalogue.json'
        contents = dict(scenes=[scene(folder, *args) for args in group])
        if mission == 'tm':
            contents['legacy_metadata'] = {'campaign': 'historical'}
        else:
            contents['identity'] = 'site'
        write(path, contents)
        sources.append(path)
    write(sources[0].with_name('catalogue_downloads.json'), {'complete': True})
    write(sources[2].with_name('catalogue_downloads.json'), {'complete': False})
    return dict(sources=sources, output=tmp_path / 'merged.json', identity='site', centre=[147.5, -35.5],
                wrs=[92, 84], sensors=SENSORS, start='2000-01-01', run_end='2021-12-31',
                extent=EXTENT, template_file=tmp_path / 'modern/template.tif',
                sensor_windows=WINDOWS, required_years=(2018, 2021))


def test_merge_catalogues(catalogues, monkeypatch):
    # Only catalogue and ledger JSON files are hashed during the merge.
    monkeypatch.setattr(acquisition, 'sha256', lambda path: pytest.fail(f'Hashed payload {path}'))
    monkeypatch.setitem(sys.modules, 'ee', None)
    output = merge_catalogues(**catalogues)
    merged = read(output)
    sources = catalogues['sources']
    records = {row['scene_id']: row for source in sources for row in read(source)['scenes']}
    order = ['first', 'window-start', 'window-end', 'another', 'template', 'cloudy', 'last']
    assert merged['scenes'] == [records[name] for name in order]
    assert merged['identity'] == 'site' and output == catalogues['output']
    assert merged['query'] == dict(centre=[147.5, -35.5], wrs=[92, 84], sensors=SENSORS,
                                   start='2000-01-01', end_exclusive='2022-01-01', processing_level='L2SP')
    assert merged['template_file'] == records['template']['file'] and merged['sensor_windows'] == WINDOWS
    assert datetime.fromisoformat(merged['merged_at']).tzinfo == timezone.utc
    expected = []
    for path, taken in zip(sources, (4, 1, 2)):
        entry = dict(path=str(path), sha256=sha256(path), scenes_total=len(read(path)['scenes']), scenes_taken=taken)
        ledger = path.with_name('catalogue_downloads.json')
        if ledger.exists():
            entry.update(ledger=str(ledger), ledger_sha256=sha256(ledger), ledger_complete=read(ledger)['complete'])
        expected.append(entry)
    assert merged['sources'] == expected

    limited = read(merge_catalogues(**{**catalogues, 'output': output.with_name('modern.json'),
                        'sensors': ['LC08'], 'sensor_windows': None, 'required_years': None}))
    assert [row['scene_id'] for row in limited['scenes']] == ['another', 'template', 'cloudy']
    assert 'sensor_windows' not in limited


@pytest.mark.parametrize('change', [
    'source-record', 'extent', 'bands', 'missing-file', 'missing-receipt', 'missing-sha256',
    'missing-mask-key', 'missing-mask', 'missing-mask-receipt', 'mask-extent', 'mask-source', 'mask-projection',
    'missing-metadata', 'extra-contract-key', 'duplicate-stem', 'duplicate-id',
    'duplicate-file', 'foreign-identity', 'wrong-wrs', 'missing-field', 'missing-year',
    'missing-template', 'empty'])
def test_merge_rejects_invalid_input(catalogues, change):
    modern, _, etm = catalogues['sources']
    path = etm if 'mask' in change else modern
    source = read(path)
    row = source['scenes'][0]
    file = Path(row['file'])
    sidecar = receipt_path(file)
    receipt = read(sidecar)
    diagnostic = row['scene_id']
    if change == 'source-record':
        row['cloud_cover'] += 1
    elif change == 'extent':
        receipt['contract']['extent'][0] += 1
    elif change == 'bands':
        receipt['contract']['bands'].pop()
    elif change == 'missing-file':
        file.unlink()
    elif change == 'missing-receipt':
        sidecar.unlink()
    elif change == 'missing-sha256':
        del receipt['sha256']
    elif change == 'missing-mask-key':
        del row['gap_mask_file']
    elif change == 'missing-mask':
        Path(row['gap_mask_file']).unlink()
    elif change == 'missing-mask-receipt':
        receipt_path(row['gap_mask_file']).unlink()
    elif change in ('mask-extent', 'mask-source'):
        # A mask left from another request: the online acquisition would download it again.
        mask_sidecar = receipt_path(row['gap_mask_file'])
        mask_receipt = read(mask_sidecar)
        if change == 'mask-extent':
            mask_receipt['contract']['extent'][0] += 1
        else:
            mask_receipt['contract']['source']['scene_id'] = 'another-scene'
        write(mask_sidecar, mask_receipt)
    elif change == 'mask-projection':
        receipt['native_projection'] = {'crs': 'EPSG:32655'}
    elif change == 'missing-metadata':
        del receipt['contract']['source']['live_metadata']
    elif change == 'extra-contract-key':
        receipt['contract']['unexpected'] = 1
    elif change.startswith('duplicate'):
        other = read(etm)['scenes'][0]
        if change == 'duplicate-stem':
            other['file'] = str(etm.parent / (file.stem + '.tiff'))
        elif change == 'duplicate-file':
            other['file'] = str(file)
        else:
            other['scene_id'] = row['scene_id']
        # Insert into the first catalogue before the original copy in etm.
        source['scenes'].append(other)
        diagnostic = 'Duplicate'
    elif change == 'foreign-identity':
        source['identity'] = 'other'
        diagnostic = path.name
    elif change == 'wrong-wrs':
        row['row'] += 1
    elif change == 'missing-field':
        del row['product_id']
    elif change == 'missing-year':
        catalogues['required_years'] = (2017, 2020)
        diagnostic = '2017'
    elif change == 'missing-template':
        catalogues['template_file'] = 'absent.tif'
        diagnostic = 'absent.tif'
    elif change == 'empty':
        catalogues['sensors'] = []
        diagnostic = catalogues['output'].name
    write(path, source)
    if change != 'missing-receipt':
        write(sidecar, receipt)
    with pytest.raises(ValueError) as error:
        merge_catalogues(**catalogues)
    assert diagnostic in str(error.value)
    assert not catalogues['output'].exists()


def test_merge_accepts_listed_identity_spelling(catalogues):
    # Older catalogues write the same site in another notation: refused as it stands, accepted when the caller
    # lists that spelling, and recorded with its source.
    older = catalogues['sources'][0]
    write(older, {**read(older), 'identity': 'NETWORK:group;site'})
    with pytest.raises(ValueError, match='identity'):
        merge_catalogues(**catalogues)
    assert not catalogues['output'].exists()
    merged = read(merge_catalogues(**catalogues, accepted_identities=['NETWORK:group;site']))
    assert merged['identity'] == 'site'
    assert merged['sources'][0]['identity'] == 'NETWORK:group;site'
    assert all('identity' not in entry for entry in merged['sources'][1:])


def test_existing_merged_catalogue(catalogues):
    output = merge_catalogues(**catalogues)
    original = read(output)
    original['merged_at'] = '2020-01-01T00:00:00+00:00'
    write(output, original)
    before = output.read_bytes()
    assert merge_catalogues(**catalogues) == output and output.read_bytes() == before
    original['template_file'] = 'other'
    write(output, original)
    before = output.read_bytes()
    with pytest.raises(ValueError, match='^Existing merged catalogue differs$'):
        merge_catalogues(**catalogues)
    assert output.read_bytes() == before


@pytest.fixture
def site_plan(tmp_path):
    (tmp_path / 'site.toml').write_text("""
[run]
name = "site"
root = "work"
start = "2018-01-01"
end = "2021-12-31"
holdout_start = "2021-01-01"
center = [147.5, -35.5]
sensors = ["LT05", "LE07", "LC08", "LC09"]
[landsat]
manifest_file = "merged.json"
wrs = [92, 84]
[forcing.retrieval]
acquisition_extent = [147, -36, 148, -35]
""")
    path = tmp_path / 'site.json'
    write(path, dict(site_key='site', config='site.toml', destination='delivery', acquire_missing_sources=True,
                     catalogue_start='2000-01-01'))
    return path


@pytest.mark.parametrize('explicit', [True, False])
def test_catalogue_grid_template(catalogues, site_plan, explicit):
    output = merge_catalogues(**catalogues)
    catalogue = read(output)
    expected = catalogue['template_file']
    if not explicit:
        del catalogue['template_file']
        expected = catalogue['scenes'][0]['file']
        write(output, catalogue)
    plan = load_plan(site_plan)
    retrieval = plan['config_values']['forcing']['retrieval']
    assert retrieval.pop('template_file') == expected
    # ensure_catalogue names the first scene, as on main (its file must not change, see the test below); the
    # site workflow applies the stated template again right after it.
    assert ensure_catalogue(plan) == output and retrieval['template_file'] == catalogue['scenes'][0]['file']
    site_workflow._catalogue_template(plan['config_values'], stated_only=True)
    assert retrieval['template_file'] == expected
    import inspect
    body = inspect.getsource(site_workflow.run_plan)
    assert body.index('ensure_catalogue(plan)') < body.index('_catalogue_template(cfg, stated_only=True)')


def test_merge_code_stays_out_of_site_sources():
    # cached_step binds the acquisition receipts of every site to the checksum of pysweb/site_sources.py. Code
    # added to that file makes all sites download their reference, meteorology and soil inputs again, so the
    # catalogue merge lives in pysweb/site_catalogue.py.
    assert not hasattr(site_sources, 'merge_catalogues') and not hasattr(site_sources, 'main')


def test_merge_cli_offline(catalogues, site_plan):
    # Exercise both CLI plan loading and receipt checks in a clean interpreter.
    script = """
import runpy, sys
def offline(event, args):
    if event == 'socket.connect' or (event == 'import' and args[0] == 'ee'):
        raise AssertionError(event)
sys.addaudithook(offline)
runpy.run_module('pysweb.site_catalogue', run_name='__main__')
"""
    # One source spells the site identity in the older notation, which the command line has to be told to accept.
    older = catalogues['sources'][0]
    write(older, {**read(older), 'identity': 'NETWORK:group;site'})
    args = ['merge', '--plan', str(site_plan), '--output', str(catalogues['output']),
            '--template', str(catalogues['template_file']), '--sensor-window', 'LE07=2018-01-01:2019-12-31',
            '--required-years', '2018:2021', '--accept-identity', 'NETWORK:group;site']
    for source in catalogues['sources']:
        args.extend(['--source', str(source)])
    subprocess.run([sys.executable, '-c', script, *args], check=True)
    # The API must accept the CLI result as the same frozen catalogue.
    assert merge_catalogues(**catalogues, accepted_identities=['NETWORK:group;site']) == catalogues['output']


def payloads(scenes):
    files = [Path(row[key]) for row in scenes for key in ('file', 'gap_mask_file') if key in row]
    return {path: path.read_bytes() for file in files for path in (file, receipt_path(file)) if path.exists()}


def test_verify_merged_acquisition(catalogues, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ee', None)
    path = merge_catalogues(**catalogues)
    scenes = read(path)['scenes']
    before = payloads(scenes)
    files = {row[key]: read(receipt_path(row[key])) for row in scenes for key in ('file', 'gap_mask_file') if key in row}
    ledger = acquisition.acquire_landsat_manifest(path, EXTENT, gee_project='unused')
    assert ledger == read(path.with_name('merged_downloads.json')) == dict(
        scenes=[row['scene_id'] for row in scenes], files=files, catalogue_sha256=sha256(path),
        extent=EXTENT, complete=True, verified_offline=True)
    assert payloads(scenes) == before


@pytest.mark.parametrize('change', [
    'scene-bytes', 'receipt', 'extent', 'source', 'bands', 'metadata', 'extra-contract-key',
    'sensor-window', 'gap-bytes', 'gap-receipt', 'gap-file', 'gap-contract'])
def test_verify_rejects_without_writes(catalogues, monkeypatch, change):
    monkeypatch.setitem(sys.modules, 'ee', None)
    path = merge_catalogues(**catalogues)
    catalogue = read(path)
    scenes = catalogue['scenes']
    row = next(r for r in scenes if r['sensor'] == 'LE07')
    file = Path(row['gap_mask_file'] if change.startswith('gap-') else row['file'])
    sidecar = receipt_path(file)
    extent = EXTENT
    if change.endswith('bytes'):
        file.write_bytes(b'changed bytes')
    elif change.endswith('receipt'):
        sidecar.unlink()
    elif change == 'gap-file':
        file.unlink()
    elif change == 'extent':
        extent = [0, 1, 2, 3]
        file = Path(scenes[0]['file'])
    elif change == 'sensor-window':
        catalogue['sensor_windows']['LE07'] = ['2000-01-01', '2000-12-31']
        write(path, catalogue)
    else:
        receipt = read(sidecar)
        contract = receipt['contract']
        if change == 'source':
            contract['source']['path'] += 1
        elif change == 'bands':
            contract['bands'].reverse()
        elif change == 'metadata':
            del contract['source']['live_metadata']
        elif change == 'extra-contract-key':
            contract['unexpected'] = 1
        elif change == 'gap-contract':
            contract['extent'] = [9, 9, 9, 9]
        write(sidecar, receipt)
    ledger = path.with_name('merged_downloads.json')
    if change == 'gap-bytes':
        ledger.write_bytes(b'previous ledger')
    before = payloads(scenes)
    with pytest.raises(ValueError, match='would require a download') as error:
        acquisition.acquire_landsat_manifest(path, extent, gee_project='unused')
    assert file.name in str(error.value)
    assert payloads(scenes) == before
    if change == 'gap-bytes':
        assert ledger.read_bytes() == b'previous ledger'
    else:
        assert not ledger.exists()


@pytest.mark.parametrize('merged,sample', [(False, False), (True, True)])
def test_online_acquisition_dispatch(catalogues, monkeypatch, merged, sample):
    path = merge_catalogues(**catalogues) if merged else catalogues['sources'][0]
    monkeypatch.setitem(sys.modules, 'ee', None)
    with pytest.raises(ModuleNotFoundError, match='ee'):
        acquisition.acquire_landsat_manifest(path, EXTENT, gee_project='unused', sample=sample)
