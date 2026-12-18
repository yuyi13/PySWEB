"""
Script: test_site_rebuild.py
Objective: Verify that the daily forcing of a site package is rebuilt from its scene fields exactly, changes only what the reconstruction rule decides, and is refused when the package, the plan or the result does not fit.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-18
Last updated: 2026-12-18
Inputs: A small synthetic package (retrieval product, provenance records, source container) written into a temporary folder.
Outputs: Assertions on the rebuilt retrieval product and on the refusals.
Usage: python -m pytest tests/workflows/test_site_rebuild.py
Dependencies: pytest, numpy, pandas, xarray, netCDF4, pysweb.
"""
from pathlib import Path
import copy
import io
import json
import tarfile
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pysweb import site_rebuild
from pysweb.forcing import reconstruct
from pysweb.io.provenance import sha256
from pysweb.site_workflow import science_identity, run_plan

START, END, BOUNDARY = '2020-09-01', '2021-04-30', '2020-12-31'
RULE = dict(acquisition_max_gap_days=64, original_max_gap_days=32, window_days=32, minimum_samples=3,
            boundary_carry=True, low_demand_gap=dict(max_gap_days=160, max_demand_days=64))


def scene_fields(scene_dates=None, sparse_pixel=False):
    """Three by four pixels; one pixel has no accepted value from late December to late February.

    sparse_pixel leaves one pixel with two accepted values before the boundary, fewer than the fill needs.
    """
    dates = pd.DatetimeIndex(scene_dates) if scene_dates is not None else pd.date_range('2020-09-05', END, freq='16D')
    rng = np.random.default_rng(7)
    etf = (.2+.5*rng.random((len(dates), 3, 4))).astype('float32')
    etf[dates > '2021-02-20'] += .25
    winter = (dates > '2020-12-20') & (dates < '2021-02-20')
    etf[dates <= '2020-12-20', 0, 0], etf[dates >= '2021-02-20', 0, 0] = .2, .8
    etf[winter, 0, 0] = np.nan
    etf[2:4, 1, 2] = np.nan
    if sparse_pixel:
        etf[(dates <= BOUNDARY) & ~np.isin(dates, dates[[1, 4]]), 2, 3] = np.nan
    ndvi = (.3+.4*rng.random(etf.shape)).astype('float32')
    ndvi[~np.isfinite(etf)] = np.nan
    coords = dict(scene_time=dates, y=[90., 60., 30.], x=[15., 45., 75., 105.])
    dims = ('scene_time', 'y', 'x')
    return xr.Dataset(dict(etf_observed=(dims, etf), ndvi_observed=(dims, ndvi),
        original_support=(dims, np.isfinite(etf).astype('float32')),
        scene_valid=(dims, np.isfinite(etf).astype('float32'))), coords=coords)


def write_package(tmp_path, rule=RULE, scene_dates=None, sparse_pixel=False):
    """A package whose daily fields come from the split reconstruction, with the records a rebuild reads."""
    package = tmp_path/'package'
    for folder in ('products', 'provenance', 'inputs'):
        (package/folder).mkdir(parents=True)
    calendar = pd.date_range(START, END)
    scenes = scene_fields(scene_dates, sparse_pixel)
    reference = xr.DataArray((3+np.zeros((len(calendar), 3, 4))+np.arange(4)*.1).astype('float32'), dims=('time', 'y', 'x'),
        coords=dict(time=calendar, y=scenes.y, x=scenes.x), attrs=dict(units='mm day-1'))
    first = package/'products/first.nc'
    xr.merge([scenes, reference.rename('reference_et')]).to_netcdf(first)
    demand = reference.mean(('y', 'x')).to_series()
    daily = site_rebuild.daily_fields(first, calendar, reconstruction=rule, development_end=BOUNDARY, demand=demand)
    product = xr.merge([scenes, reference.rename('reference_et'), daily])
    product.attrs.update(daily.attrs, component_schema='test')
    encoding = {}
    for name, field in product.data_vars.items():
        encoding[name] = dict(zlib=True, complevel=3, chunksizes=tuple(min(size, 64) for size in field.shape))
        if field.dtype.kind == 'f':
            encoding[name].update(dtype='float32', _FillValue=np.float32(np.nan))
        else:
            encoding[name]['_FillValue'] = None
    product.to_netcdf(package/'products/SSEBop_ET.nc', encoding=encoding)
    first.unlink()
    cfg = dict(run=dict(root=str(tmp_path), name='work', start=START, end=END, analysis_start='2020-10-01',
            holdout_start='2021-01-01', state_timing='start', workers=1, sensors=['LC08', 'LC09'],
            extent=[0, 0, 1, 1], center=[.5, .5], chip_size_m=90.),
        calibration=dict(enabled=False), spinup=dict(enabled=False), soil=dict(reference_file=str(tmp_path/'soil.nc')),
        model=dict(reference_file=str(tmp_path/'old-reference.json')), landsat=dict(manifest_file=str(tmp_path/'scenes.json')),
        forcing=dict(reconstruction=copy.deepcopy(rule), retrieval=dict(dem_file=str(tmp_path/'dem.tif'),
            template_file=str(tmp_path/'template.tif'), meteorology_files=dict(et_tall_crop=str(tmp_path/'met.nc')))))
    for name in ('soil.nc', 'dem.tif', 'template.tif', 'met.nc'):
        (tmp_path/name).write_text(name)
    (tmp_path/'scenes.json').write_text(json.dumps(dict(scenes=[dict(product_id='a', file='a.tif')])))
    (tmp_path/'old-reference.json').write_text('{"artifact_id": "reference"}')
    retained = tmp_path/'retained'
    retained.mkdir()
    (retained/'clay_a.nc').write_text('clay')
    old_plan = dict(site_key='site', development_end=BOUNDARY, scientific_baseline='baseline',
                    derive_physical_reference=True, implementation_commit='old', run_id='old-run')
    records = {'site_plan.json': old_plan, 'resolved_config.json': cfg,
        'reference-validation.json': dict(passed=True, sha256=sha256(tmp_path/'old-reference.json')),
        'chip-window.json': dict(shape=[3, 4]), 'selected-scenes.json': dict(scenes=[]),
        'padding_acceptance.json': dict(scenes=[]), 'scene-calendar.json': dict(first_supported_scene='2020-09-05')}
    if 'low_demand_gap_json' in daily.attrs:
        records['low-demand-gaps.json'] = json.loads(daily.attrs['low_demand_gap_json'])
    for name, value in records.items():
        (package/'provenance'/name).write_text(json.dumps(value))
    (package/'provenance/scenes.json').write_text((tmp_path/'scenes.json').read_text())
    members = {'raw/landcover.tif': b'cover', 'inputs/soil_native/clay_a.nc': b'clay'}
    with tarfile.open(package/'inputs/sources.tar', 'w') as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    import hashlib
    (package/'inputs/sources.manifest.json').write_text(json.dumps(dict(passed=True,
        files={name: dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()) for name, payload in members.items()},
        archive_sha256=sha256(package/'inputs/sources.tar'))))
    seal(package)
    new_cfg = copy.deepcopy(cfg)
    new_cfg['run']['root'] = str(tmp_path/'new')
    new_cfg['forcing']['reconstruction']['partition'] = 'none'
    base = tmp_path/'new/work'
    base.mkdir(parents=True)
    (base/'physical-reference.json').write_text((tmp_path/'old-reference.json').read_text())
    new_cfg['model']['reference_file'] = str(base/'physical-reference.json')
    plan = dict(site_key='site', development_end=BOUNDARY, scientific_baseline='baseline', implementation_commit='new',
        run_id='new-run', config_values=new_cfg, base=str(base), destination=str(tmp_path/'dataset'), retained_soil=str(retained),
        rebuild_from_package=dict(package=str(package), output_manifest_sha256=sha256(package/'provenance/output_manifest.json')))
    return package, plan, demand


def seal(package):
    files = {str(path.relative_to(package)): dict(bytes=path.stat().st_size, sha256=sha256(path))
             for path in sorted(package.rglob('*')) if path.is_file() and path.name != 'output_manifest.json'}
    (package/'provenance/output_manifest.json').write_text(json.dumps(dict(passed=True, files=files)))


def footprint(package, monkeypatch, offset=0.):
    """Stand in for the alignment of the meteorology: the stored demand with one more column of the footprint."""
    with xr.open_dataset(package/'products/SSEBop_ET.nc') as ds:
        stored = ds.reference_et.load()
    edge = stored.isel(x=[-1]).assign_coords(x=[135.])+np.float32(.1)
    wide = xr.concat([stored, edge], 'x')+np.float32(offset)
    monkeypatch.setattr(site_rebuild, 'footprint_demand', lambda plan, derived, dates: wide)
    return wide


def test_scene_fields_give_back_the_stored_daily_fields(tmp_path):
    package, plan, demand = write_package(tmp_path)
    product = package/'products/SSEBop_ET.nc'
    calendar = pd.date_range(START, END)
    again = site_rebuild.daily_fields(product, calendar, reconstruction=RULE, development_end=BOUNDARY, demand=demand)
    record = site_rebuild.compare_with_stored(product, again)
    assert set(record) == {*site_rebuild.DAILY_VALUES, *site_rebuild.DAILY_FLAGS}
    assert all(item == dict(differing_values=0, largest_difference=0.0) for item in record.values())
    # A changed value and a lost value are both found.
    changed = again.copy(deep=True)
    changed['ET'][5, 1, 1] += .01
    assert site_rebuild.compare_with_stored(product, changed)['ET']['largest_difference'] == pytest.approx(.01, rel=1e-3)
    changed['etf_interp'][5, 1, 1] = np.nan
    assert site_rebuild.compare_with_stored(product, changed)['etf_interp']['largest_difference'] == float('inf')
    changed = again.copy(deep=True)
    changed['reconstructed'][5, 1, 1] = 1-changed['reconstructed'][5, 1, 1]
    assert site_rebuild.compare_with_stored(product, changed)['reconstructed']['differing_values'] == 1
    with pytest.raises(ValueError, match='differ in name'):
        site_rebuild.compare_with_stored(product, again.drop_vars('f_t'))


def test_rebuilt_product_changes_only_what_the_rule_decides(tmp_path):
    package, plan, demand = write_package(tmp_path)
    product, output = package/'products/SSEBop_ET.nc', tmp_path/'rebuilt.nc'
    calendar = pd.date_range(START, END)
    rule = dict(RULE, partition='none')
    fields = site_rebuild.daily_fields(product, calendar, reconstruction=rule, development_end=BOUNDARY, demand=demand)
    site_rebuild.write_product(product, output, fields, dict(fields.attrs))
    with xr.open_dataset(product) as old, xr.open_dataset(output) as new:
        assert list(old.variables) == list(new.variables)
        for name in old.variables:
            assert old[name].dtype == new[name].dtype and old[name].dims == new[name].dims
            assert old[name].encoding['dtype'] == new[name].encoding['dtype']
            if name not in (*site_rebuild.DAILY_VALUES, *site_rebuild.DAILY_FLAGS):
                xr.testing.assert_identical(old[name], new[name])
        # The rebuilt values are the ones the reconstruction gives for one series.
        scenes = xr.Dataset(dict(etf=old.etf_observed, ndvi=old.ndvi_observed,
                                 original_support=old.original_support)).rename(scene_time='time').load()
        direct = reconstruct(scenes, calendar, development_end=BOUNDARY, demand=demand, **rule)
        np.testing.assert_array_equal(new.etf_interp.values, direct.etf.values.astype('float32'))
        np.testing.assert_array_equal(new.ET.values, (direct.etf*old.reference_et).values.astype('float32'))
        np.testing.assert_array_equal(new.boundary_extrapolated.values, direct.boundary_extrapolated.values)
        # The pixel without a winter value: a step at the boundary in the package, none after the rebuild.
        step = lambda ds: float(ds.etf_interp.sel(time='2021-01-01')[0, 0]-ds.etf_interp.sel(time=BOUNDARY)[0, 0])
        assert abs(step(old)) > .1 and abs(step(new)) < .02
        assert new.attrs['reconstruction_partition'] == 'none' and 'reconstruction_partition' not in old.attrs
        assert new.attrs['component_schema'] == 'test'
    change = site_rebuild.describe_change(product, fields, BOUNDARY)
    assert change['values_lost'] == 0 and change['changed_days'] > 0
    # Every pixel has a value on each development day in both versions, so the model support stays.
    assert change['pixels_complete_in_development'] == [12, 12] and change['pixels_newly_complete_in_development'] == 0
    assert change['first_day_with_gain'] is None
    same = site_rebuild.daily_fields(product, calendar, reconstruction=RULE, development_end=BOUNDARY, demand=demand)
    assert site_rebuild.describe_change(product, same, BOUNDARY)['largest_change'] == 0
    # Days far from the boundary keep their values.
    assert change['first_changed_day'] > '2020-11-01' and change['last_changed_day'] < '2021-03-15'


def test_change_record_counts_pixels_that_become_complete_in_development(tmp_path):
    # Two accepted values before the boundary do not fill the development days; with the later values they do.
    package, plan, demand = write_package(tmp_path, sparse_pixel=True)
    product = package/'products/SSEBop_ET.nc'
    calendar = pd.date_range(START, END)
    fields = site_rebuild.daily_fields(product, calendar, reconstruction=dict(RULE, partition='none'),
                                       development_end=BOUNDARY, demand=demand)
    change = site_rebuild.describe_change(product, fields, BOUNDARY)
    assert change['pixels_complete_in_development'] == [11, 12] and change['pixels_newly_complete_in_development'] == 1
    assert change['values_gained'] > 0 and change['first_day_with_gain'] <= BOUNDARY and change['values_lost'] == 0


def test_acquire_verifies_the_package_and_unpacks_its_sources(tmp_path):
    package, plan, _ = write_package(tmp_path)
    outputs = site_rebuild.acquire(plan)
    base = Path(plan['base'])
    assert (base/'raw/landcover.tif').read_bytes() == b'cover'
    assert (base/'inputs/soil_native/clay_a.nc').read_bytes() == b'clay'
    record = json.loads((base/'acquisition_inputs.json').read_text())
    assert record['passed'] and record['source_implementation_commit'] == 'old' and not record['scenes_downloaded']
    assert base/'acquisition_inputs.json' in outputs and len(outputs) == 3
    # The partition is the only scientific setting that may differ.
    other = copy.deepcopy(plan)
    other['config_values']['forcing']['reconstruction']['window_days'] = 48
    with pytest.raises(ValueError, match='more than the reconstruction partition'):
        site_rebuild.acquire(other)
    other = copy.deepcopy(plan)
    other['development_end'] = '2019-12-31'
    with pytest.raises(ValueError, match='development_end'):
        site_rebuild.acquire(other)
    # A package set aside without its inputs: the plan names the folder that holds the source container.
    held = tmp_path/'held'
    (package/'inputs').rename(held)
    with pytest.raises(ValueError, match='missing or changed: inputs/sources.tar'):
        site_rebuild.acquire(plan)
    elsewhere = copy.deepcopy(plan)
    elsewhere['rebuild_from_package']['source_container'] = str(held)
    assert len(site_rebuild.acquire(elsewhere)) == 3
    (held/'sources.tar').write_bytes(b'another container')
    with pytest.raises(ValueError, match='missing or changed: inputs/sources.tar'):
        site_rebuild.acquire(elsewhere)
    (base/'physical-reference.json').write_text('{"artifact_id": "another"}')
    with pytest.raises(ValueError, match='physical reference'):
        site_rebuild.acquire(plan)


@pytest.mark.parametrize('key', ['derive_physical_reference', 'acquire_missing_sources', 'reuse_pilot'])
def test_rebuild_refuses_plans_that_make_their_own_sources_or_reference(tmp_path, key):
    package, plan, _ = write_package(tmp_path)
    with pytest.raises(ValueError, match=key):
        site_rebuild.acquire({**plan, key: True})
    with pytest.raises(ValueError, match='reuses the physical reference'):
        site_rebuild.validate({**plan, 'reference_coverage_policy': dict(minimum_valid_fraction=.99)})


def test_changed_package_is_refused(tmp_path):
    package, plan, _ = write_package(tmp_path)
    with (package/'products/SSEBop_ET.nc').open('ab') as handle:
        handle.write(b'x')
    with pytest.raises(ValueError, match='missing or changed: products/SSEBop_ET.nc'):
        site_rebuild.acquire(plan)
    seal(package)
    with pytest.raises(ValueError, match='not the one the plan names'):
        site_rebuild.acquire(plan)


def test_retrieve_writes_the_product_and_its_records(tmp_path, monkeypatch):
    package, plan, _ = write_package(tmp_path)
    footprint(package, monkeypatch)
    site_rebuild.acquire(plan)
    outputs = site_rebuild.retrieve(plan)
    base = Path(plan['base'])
    product = base/f'ssebop/et_daily_ssebop_{START}_{END}.nc'
    record = json.loads((base/'forcing-rebuild.json').read_text())
    assert record['passed'] and record['output_sha256'] == sha256(product)
    assert max(item['largest_difference'] for item in record['identity'].values()) == 0
    assert record['change']['values_lost'] == 0 and record['change']['changed_days'] > 0
    assert record['rule']['partition'] == 'none' and 'partition' not in record['source_rule']
    for name in ('selected-scenes.json', 'ssebop/padding_acceptance.json', 'ssebop/scene-calendar.json',
                 'ssebop/low-demand-gaps.json', 'forcing-rebuild.json'):
        assert base/name in outputs
    assert (base/'selected-scenes.json').read_text() == (package/'provenance/selected-scenes.json').read_text()
    with xr.open_dataset(product) as new, xr.open_dataset(package/'products/SSEBop_ET.nc') as old:
        xr.testing.assert_identical(new.etf_observed, old.etf_observed)
        assert not np.array_equal(new.etf_interp.values, old.etf_interp.values, equal_nan=True)
    # The same rule as the package gives the same daily fields back.
    plan['config_values']['forcing']['reconstruction'].pop('partition')
    site_rebuild.retrieve(plan)
    assert json.loads((base/'forcing-rebuild.json').read_text())['change']['changed_days'] == 0
    with xr.open_dataset(product) as new, xr.open_dataset(package/'products/SSEBop_ET.nc') as old:
        for name in old.data_vars:
            xr.testing.assert_identical(new[name], old[name])
        assert 'reconstruction_partition' not in new.attrs
    (base/'chip-window.json').write_text(json.dumps(dict(shape=[3, 4])))
    site_rebuild.check_chip_window(plan)
    (base/'chip-window.json').write_text(json.dumps(dict(shape=[3, 5])))
    with pytest.raises(ValueError, match='chip window'):
        site_rebuild.check_chip_window(plan)


def test_retrieve_refuses_another_reference_demand(tmp_path, monkeypatch):
    package, plan, _ = write_package(tmp_path)
    footprint(package, monkeypatch, offset=.001)
    with pytest.raises(ValueError, match='reference demand'):
        site_rebuild.retrieve(plan)


def test_retrieve_refuses_stored_fields_that_the_scenes_do_not_give(tmp_path, monkeypatch):
    package, plan, _ = write_package(tmp_path)
    import netCDF4 as nc
    with nc.Dataset(package/'products/SSEBop_ET.nc', 'a') as ds:
        ds['etf_interp'][40, 1, 1] = .999
    seal(package)
    plan['rebuild_from_package']['output_manifest_sha256'] = sha256(package/'provenance/output_manifest.json')
    footprint(package, monkeypatch)
    with pytest.raises(ValueError, match='do not give back'):
        site_rebuild.retrieve(plan)
    record = json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())
    assert not record['passed'] and record['identity']['etf_interp']['differing_values'] == 1


def test_retrieve_refuses_a_gap_across_the_boundary_that_the_rule_does_not_admit(tmp_path, monkeypatch):
    # No scene between 31 October and 6 March: 126 days of full demand, carried from both sides by the split.
    dates = [*pd.date_range('2020-09-05', '2020-10-31', freq='8D'), *pd.date_range('2021-03-06', END, freq='8D')]
    package, plan, _ = write_package(tmp_path, scene_dates=dates)
    footprint(package, monkeypatch)
    with pytest.raises(ValueError, match='without forcing'):
        site_rebuild.retrieve(plan)
    record = json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())
    assert not record['passed'] and record['change']['first_day_with_loss'] == '2020-11-01'
    assert record['change']['last_day_with_loss'] == '2021-03-05'
    assert not (Path(plan['base'])/f'ssebop/et_daily_ssebop_{START}_{END}.nc').exists()


def test_rebuild_source_is_part_of_the_science_identity(tmp_path):
    package, plan, _ = write_package(tmp_path)
    plain = {key: value for key, value in plan.items() if key != 'rebuild_from_package'}
    assert science_identity(plain) != science_identity(plan)
    other = copy.deepcopy(plan)
    other['rebuild_from_package']['output_manifest_sha256'] = 'another package'
    assert science_identity(other) != science_identity(plan)


def test_workflow_sends_the_first_stages_of_a_rebuild_to_the_package(tmp_path, monkeypatch):
    import pysweb.site_workflow as workflow
    package, plan, _ = write_package(tmp_path)
    footprint(package, monkeypatch)
    plan['config'] = str(tmp_path/'site.toml')
    called = []
    def refuse(name):
        def stage(plan):
            raise AssertionError(f'{name} of the ordinary workflow ran')
        return stage
    monkeypatch.setattr(workflow, 'acquire', refuse('acquire'))
    monkeypatch.setattr(workflow, 'retrieve', refuse('retrieve'))
    def preprocess(plan):
        called.append('preprocess')
        window = Path(plan['base'])/'chip-window.json'
        window.write_text(json.dumps(dict(shape=[3, 4])))
        return [window]
    monkeypatch.setattr(workflow, 'preprocess', preprocess)
    run_plan(plan, ['acquire', 'retrieve', 'preprocess'])
    base = Path(plan['base'])
    assert called == ['preprocess']
    assert all(json.loads((base/f'receipts/{stage}.json').read_text())['passed'] for stage in ('acquire', 'retrieve', 'preprocess'))
    assert (base/f'ssebop/et_daily_ssebop_{START}_{END}.nc').exists()
    # A chip that differs from the one of the package stops the stage.
    def another(plan):
        window = Path(plan['base'])/'chip-window.json'
        window.write_text(json.dumps(dict(shape=[9, 9])))
        return [window]
    monkeypatch.setattr(workflow, 'preprocess', another)
    (base/'chip-window.json').write_text('{}')
    with pytest.raises(ValueError, match='chip window'):
        run_plan(plan, ['preprocess'])
    with pytest.raises(ValueError, match='derive_physical_reference'):
        run_plan({**plan, 'derive_physical_reference': True}, ['acquire'])
