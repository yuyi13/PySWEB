"""
Script: test_site_rebuild.py
Objective: Verify that the daily forcing of a site package is rebuilt from its scene fields exactly, changes only what the reconstruction rule decides, and is refused when the package, the plan or the result does not fit.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-18
Last updated: 2026-12-21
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


def test_rebuild_takes_a_record_of_the_aridity_rule_in_the_place_of_the_reference_of_its_package(tmp_path):
    """The dry bound acts after the retrieval: the ET of the package stays, and the record of the rule is named."""
    from pysweb import aridity_bound
    from pysweb.site_workflow import references

    package, plan, _ = write_package(tmp_path)
    base = Path(plan['base'])
    # The reference of the package, named again: nothing is replaced.
    site_rebuild.acquire(plan)
    assert json.loads((base/'acquisition_inputs.json').read_text())['replaced_reference'] is None
    # A record of the rule for this site.
    rule = aridity_bound.derive(base/'dry_bound', name='site', aridity_index=.3)
    named = base/'dry_bound/reference.json'
    with_rule = copy.deepcopy(plan)
    with_rule['config_values']['model']['reference_file'] = str(named)
    assert len(site_rebuild.acquire(with_rule)) == 3
    record = json.loads((base/'acquisition_inputs.json').read_text())
    assert record['passed'] and record['replaced_reference'] == dict(
        schema_version='aridity-rule-v1', artifact_id=rule['artifact_id'], sha256=sha256(named), aridity_index=.3,
        dry_reference_factor=.5, package_reference_sha256=sha256(tmp_path/'old-reference.json'))
    # The record enters the identity of the plan through its content; the reference of the package adds nothing to it.
    assert 'aridity_rule_reference' not in science_identity(plan)
    assert science_identity(with_rule) == dict(science_identity(plan), aridity_rule_reference=rule['artifact_id'])
    wetter = aridity_bound.derive(base/'wetter', name='site', aridity_index=.8)
    in_a_wetter_climate = copy.deepcopy(plan)
    in_a_wetter_climate['config_values']['model']['reference_file'] = str(base/'wetter/reference.json')
    assert science_identity(in_a_wetter_climate)['aridity_rule_reference'] == wetter['artifact_id'] != rule['artifact_id']
    # Its file is among the inputs whose checksums the receipts hold, and the stage references takes it as it is.
    from pysweb.site_workflow import external_inputs
    assert named in external_inputs(with_rule)
    assert record['retained_inputs'][str(named.resolve())]['sha256'] == sha256(named)
    assert references(with_rule) == [base/'reference-validation.json']
    assert json.loads((base/'reference-validation.json').read_text()) == dict(
        passed=True, mode='reuse_fixed', path=str(named), sha256=sha256(named))
    # A record of the rule for another site is refused, and so is one that was changed.
    aridity_bound.derive(base/'other', name='another-site', aridity_index=.3)
    other = copy.deepcopy(plan)
    other['config_values']['model']['reference_file'] = str(base/'other/reference.json')
    with pytest.raises(ValueError, match='The record of the aridity rule was written for another site: another-site'):
        site_rebuild.acquire(other)
    named.write_text(named.read_text().replace('"site": "site"', '"site": "elsewhere"'))
    with pytest.raises(ValueError, match='modified reference record of the aridity rule'):
        site_rebuild.acquire(with_rule)
    # Any other file still has to be the reference of the package.
    for content in ('{"schema_version": "gssm-native-p01-p99-v1", "artifact_id": "another"}', '{"artifact_id": "another"}',
                    'no record', '[1, 2]'):
        named.write_text(content)
        with pytest.raises(ValueError, match='The physical reference differs from the one of the package'):
            site_rebuild.acquire(with_rule)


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


def test_rebuilt_product_takes_the_partition_label_from_its_new_fields(tmp_path):
    # A package made as one series and rebuilt under the split rule must not keep the label of its source.
    package, plan, demand = write_package(tmp_path, rule=dict(RULE, partition='none'))
    product, output = package/'products/SSEBop_ET.nc', tmp_path/'rebuilt.nc'
    with xr.open_dataset(product) as old:
        assert old.attrs['reconstruction_partition'] == 'none'
    fields = site_rebuild.daily_fields(product, pd.date_range(START, END), reconstruction=RULE,
                                       development_end=BOUNDARY, demand=demand)
    site_rebuild.write_product(product, output, fields, dict(fields.attrs))
    with xr.open_dataset(output) as new:
        assert 'reconstruction_partition' not in new.attrs and new.attrs['component_schema'] == 'test'
        assert new.attrs['low_demand_gap_json'] == fields.attrs['low_demand_gap_json']


@pytest.mark.parametrize('key, inside', [('destination', ''), ('destination', 'products'), ('base', 'work')])
def test_rebuild_refuses_to_write_into_the_package_it_reads(tmp_path, key, inside):
    package, plan, _ = write_package(tmp_path)
    site_rebuild.validate(plan)
    with pytest.raises(ValueError, match=f'cannot write into the package it reads: {key}'):
        site_rebuild.validate({**plan, key: str(package/inside)})
    with pytest.raises(ValueError, match='cannot write into the package it reads'):
        site_rebuild.acquire({**plan, key: str(package/inside)})


def test_lost_ndvi_values_are_counted_and_refused(tmp_path, monkeypatch):
    package, plan, demand = write_package(tmp_path)
    product = package/'products/SSEBop_ET.nc'
    fields = site_rebuild.daily_fields(product, pd.date_range(START, END), reconstruction=dict(RULE, partition='none'),
                                       development_end=BOUNDARY, demand=demand)
    assert site_rebuild.describe_change(product, fields, BOUNDARY)['ndvi_values_lost'] == 0
    fewer = fields.copy(deep=True)
    fewer['ndvi_interp'][3:8, 1, 1] = np.nan
    change = site_rebuild.describe_change(product, fewer, BOUNDARY)
    assert change['ndvi_values_lost'] == 5 and change['values_lost'] == 0
    # The stage stops on lost NDVI values as it does on lost values of the ET fraction.
    footprint(package, monkeypatch)
    original = site_rebuild.daily_fields
    def without_ndvi(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs['reconstruction'].get('partition') == 'none':
            result['ndvi_interp'][3:8, 1, 1] = np.nan
        return result
    monkeypatch.setattr(site_rebuild, 'daily_fields', without_ndvi)
    with pytest.raises(ValueError, match='5 of NDVI without forcing'):
        site_rebuild.retrieve(plan)
    assert not json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())['passed']
    assert not (Path(plan['base'])/f'ssebop/et_daily_ssebop_{START}_{END}.nc').exists()


def test_default_partition_written_out_keeps_the_science_identity(tmp_path):
    package, plan, _ = write_package(tmp_path)
    absent, written = copy.deepcopy(plan), copy.deepcopy(plan)
    del absent['config_values']['forcing']['reconstruction']['partition']
    written['config_values']['forcing']['reconstruction']['partition'] = 'development'
    assert science_identity(absent) == science_identity(written)
    assert science_identity(plan) != science_identity(absent)
    # The plan itself keeps what it states.
    assert written['config_values']['forcing']['reconstruction']['partition'] == 'development'


def test_rebuild_equals_a_fresh_retrieval_of_the_same_scenes(tmp_path):
    """No stand-in: scenes go through the scene workflow twice, under the split rule (A) and as one series (B).

    Under its own rule A gives back its daily fields; rebuilt as one series it equals B in every variable and
    attribute, and the demand of the footprint is the stored one. The package fixture above builds its daily
    fields with site_rebuild.daily_fields itself, so only this test sees a wrong formula in that function.
    """
    import rasterio
    from rasterio import Affine
    from rasterio.warp import transform_bounds
    from tests.io.test_native_grids import raster
    from pysweb.ssebop.scene_protocol import run_scene_workflow
    transform = Affine(30, 0, 496160, 0, -30, 6103840)
    source_grid = raster(np.ones((256, 256)), transform)
    target = source_grid.isel(x=slice(122, 134), y=slice(122, 134))
    extent = list(transform_bounds(target.rio.crs, 'EPSG:4326', *target.rio.bounds(), densify_pts=21))
    rng = np.random.default_rng(11)
    days = pd.date_range('2014-05-20', '2014-08-24', freq='8D')
    days = days[(days < '2014-07-01') | (days > '2014-07-20')]
    scenes = []
    for index, day in enumerate(days):
        path = tmp_path/f'LC08_001001_{day:%Y%m%d}.tif'
        thermal = np.full((256, 256), 42000)+rng.integers(-900, 900, (256, 256))
        qa = np.zeros((256, 256))
        if index in (2, 3, 5, 6):
            qa[124:128, 123:130] = 1 << 3
        if index >= 6:
            qa[130:132, 130:133] = 1 << 3
        data = np.stack([thermal, np.full((256, 256), 12000+300*(index % 4)), np.full((256, 256), 23000-200*(index % 3)),
                         qa, np.zeros((256, 256))]).astype('uint16')
        with rasterio.open(path, 'w', driver='GTiff', width=256, height=256, count=5, dtype='uint16',
                           crs=source_grid.rio.crs, transform=transform) as dst:
            dst.write(data)
            dst.descriptions = ('ST_B10', 'SR_B4', 'SR_B5', 'QA_PIXEL', 'QA_RADSAT')
        scenes.append(str(path))
    dem, landcover = tmp_path/'dem.tif', tmp_path/'worldcover.tif'
    (source_grid*100).rio.to_raster(dem)
    (source_grid*40).rio.to_raster(landcover)
    geographic = raster(np.ones((6, 6)), Affine(.1, 0, 8.7, 0, -.1, 55.3), 'EPSG:4326')
    dates, files = pd.date_range('2013-01-01', '2014-12-31'), {}
    season = xr.DataArray(4+2*np.sin(2*np.pi*np.arange(len(dates))/365.), dims='time', coords={'time': dates})
    for name, value in dict(tmax=30., tmin=15., rs=20., ea=1.5, et_tall_crop=1.).items():
        field = (geographic*value).expand_dims(time=dates)
        if name == 'et_tall_crop':
            # Demand varies in time and across the footprint, so that its mean depends on the footprint.
            field = (field*season).transpose('time', 'y', 'x')*(1+.01*xr.DataArray(np.arange(6), dims='x', coords={'x': geographic.x}))
        field.rename(name).to_netcdf(tmp_path/f'{name}.nc')
        files[name] = str(tmp_path/f'{name}.nc')
    padding = dict(primary_bounds=[497120, 6097120, 502880, 6102880], comparison_bounds=list(source_grid.rio.bounds()),
                   crs='EPSG:32632', maximum_fallback_fraction=1e-8, minimum_agreement=.99, maximum_p99_difference=.01)
    boundary, period = '2014-06-30', ('2014-05-16', '2014-08-28')
    calendar = pd.date_range(*period)
    rule = dict(acquisition_max_gap_days=16, original_max_gap_days=16, boundary_carry=True, minimum_samples=3,
                low_demand_gap=dict(max_gap_days=40, max_demand_days=40))
    products = {}
    for partition in ('development', 'none'):
        protocol = dict(development_end=boundary, climatology_start='2013-01-01', climatology_end='2013-12-31',
                        meteorology_files=files, scene_cache_dir=str(tmp_path/f'cache_{partition}'), padding=padding,
                        landcover_file=str(landcover))
        products[partition] = run_scene_workflow(date_range=f'{period[0]} to {period[1]}', scene_files=scenes,
            gapfill_products={}, dem=str(dem), output_dir=tmp_path/f'seb_{partition}', extent=extent, protocol=protocol,
            reconstruction=dict(rule) if partition == 'development' else dict(rule, partition='none'), workers=1)
    split, single = products['development'], products['none']
    plan = dict(config_values=dict(run=dict(extent=extent),
                                   forcing=dict(retrieval=dict(template_file=scenes[0], meteorology_files=files))))
    demand = site_rebuild.footprint_demand(plan, False, calendar)
    with xr.open_dataset(split, decode_coords='all') as ds:
        stored = ds.reference_et.load()
    np.testing.assert_array_equal(demand.sel(x=stored.x, y=stored.y).transpose(*stored.dims).values, stored.values)
    series = demand.mean([dim for dim in demand.dims if dim != 'time'], skipna=True).to_series()
    exact = dict(differing_values=0, largest_difference=0.0)
    again = site_rebuild.daily_fields(split, calendar, reconstruction=rule, development_end=boundary, demand=series)
    assert all(item == exact for item in site_rebuild.compare_with_stored(split, again).values())
    rebuilt = site_rebuild.daily_fields(split, calendar, reconstruction=dict(rule, partition='none'),
                                        development_end=boundary, demand=series)
    against_single = site_rebuild.compare_with_stored(single, rebuilt)
    assert set(against_single) >= {*site_rebuild.DAILY_VALUES, *site_rebuild.DAILY_FLAGS}
    assert all(item == exact for item in against_single.values())
    # The two rules differ on these scenes, so the comparison above is not empty.
    assert sum(item['differing_values'] for item in site_rebuild.compare_with_stored(split, rebuilt).values()) > 1000
    output = tmp_path/'rebuilt.nc'
    site_rebuild.write_product(split, output, rebuilt, dict(rebuilt.attrs))
    with xr.open_dataset(output, decode_coords='all') as new, xr.open_dataset(single, decode_coords='all') as fresh:
        assert set(new.variables) == set(fresh.variables) and dict(new.attrs) == dict(fresh.attrs)
        for name in fresh.variables:
            assert new[name].dtype == fresh[name].dtype
            np.testing.assert_array_equal(new[name].values, fresh[name].values)
        # The gap across the boundary is judged as one gap by the single series only.
        assert json.loads(new.attrs['low_demand_gap_json'])['gaps'][0]['admitted']
    with xr.open_dataset(split) as old:
        assert json.loads(old.attrs['low_demand_gap_json'])['gaps'] == []


def test_unpassed_manifest_and_another_scene_catalogue_are_refused(tmp_path):
    package, plan, _ = write_package(tmp_path)
    # Another scene catalogue than the one the package was made with.
    catalogue = Path(plan['config_values']['landsat']['manifest_file'])
    catalogue.write_text(json.dumps(dict(scenes=[dict(product_id='b', file='b.tif')])))
    with pytest.raises(ValueError, match='scene catalogue differs'):
        site_rebuild.acquire(plan)
    # A package whose manifest does not state that it passed.
    manifest = package/'provenance/output_manifest.json'
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), passed=False)))
    unpassed = copy.deepcopy(plan)
    unpassed['rebuild_from_package']['output_manifest_sha256'] = sha256(manifest)
    with pytest.raises(ValueError, match='not marked as passed'):
        site_rebuild.acquire(unpassed)


LATER = '2020-09-20'


def test_rebuild_may_start_later_than_its_package(tmp_path, monkeypatch):
    # A precipitation product can begin after the first day of a package; the run then starts with it.
    package, plan, _ = write_package(tmp_path)
    footprint(package, monkeypatch)
    base = Path(plan['base'])
    site_rebuild.acquire(plan)
    site_rebuild.retrieve(plan)
    full_path = base/f'ssebop/et_daily_ssebop_{START}_{END}.nc'
    with xr.open_dataset(full_path) as ds:
        full = ds.load()
    full_record = json.loads((base/'forcing-rebuild.json').read_text())
    assert full_record['calendar'] == dict(package_start=START, start=START, end=END, leading_days_left_out=0,
                                           reconstructed_on='calendar of the package')
    assert 'rebuild_calendar' not in full.attrs
    later = copy.deepcopy(plan)
    later['config_values']['run']['start'] = LATER
    assert len(site_rebuild.acquire(later)) == 3
    outputs = site_rebuild.retrieve(later)
    product = base/f'ssebop/et_daily_ssebop_{LATER}_{END}.nc'
    assert product in outputs
    record = json.loads((base/'forcing-rebuild.json').read_text())
    assert record['passed'] and record['output_sha256'] == sha256(product)
    assert record['calendar'] == dict(package_start=START, start=LATER, end=END, leading_days_left_out=19,
                                      reconstructed_on='calendar of the package')
    # The identity test and the change record still cover the calendar of the package.
    assert record['identity'] == full_record['identity'] and record['change'] == full_record['change']
    with xr.open_dataset(product) as ds:
        cut = ds.load()
    assert pd.DatetimeIndex(cut.time.values).equals(pd.date_range(LATER, END))
    # Every kept day holds the value of the rebuild over the whole calendar, and all scenes stay, also earlier ones.
    assert set(cut.data_vars) == set(full.data_vars)
    for name in full.data_vars:
        expected = full[name].sel(time=slice(LATER, END)) if 'time' in full[name].dims else full[name]
        xr.testing.assert_identical(cut[name], expected)
    assert pd.Timestamp(cut.scene_time.values[0]) < pd.Timestamp(LATER)
    assert cut.attrs['rebuild_calendar'] == f'daily fields reconstructed from {START} and kept from {LATER}'
    assert {key: value for key, value in cut.attrs.items() if key != 'rebuild_calendar'} == full.attrs
    assert json.loads((base/'ssebop/low-demand-gaps.json').read_text()) == json.loads(full.attrs['low_demand_gap_json'])
    # A value near the first kept day rests on a scene before it, so a reconstruction on the cut calendar differs.
    assert np.isfinite(cut.etf_interp.isel(time=0).values).any()


@pytest.mark.parametrize('start, end, message', [
    ('2020-08-31', END, 'cannot start before its package'),
    ('2020-10-02', END, 'cannot start after the first day of its analysis'),
    (LATER, '2021-04-29', 'more than the reconstruction partition')])
def test_rebuild_calendar_outside_the_package_is_refused(tmp_path, start, end, message):
    package, plan, _ = write_package(tmp_path)
    plan['config_values']['run'].update(start=start, end=end)
    with pytest.raises(ValueError, match=message):
        site_rebuild.acquire(plan)


def test_rebuild_may_start_on_the_first_day_of_its_analysis(tmp_path):
    package, plan, _ = write_package(tmp_path)
    plan['config_values']['run']['start'] = '2020-10-01'
    assert len(site_rebuild.acquire(plan)) == 3


def test_later_start_is_part_of_the_science_identity(tmp_path):
    package, plan, _ = write_package(tmp_path)
    later = copy.deepcopy(plan)
    later['config_values']['run']['start'] = LATER
    assert science_identity(later) != science_identity(plan)


def test_written_product_refuses_days_that_do_not_fit(tmp_path):
    package, plan, demand = write_package(tmp_path)
    product = package/'products/SSEBop_ET.nc'
    calendar = pd.date_range(START, END)
    fields = site_rebuild.daily_fields(product, calendar, reconstruction=RULE, development_end=BOUNDARY, demand=demand)
    with pytest.raises(ValueError, match='does not hold the days of the output'):
        site_rebuild.write_product(product, tmp_path/'new.nc', fields, {}, first_day=19)
    with pytest.raises(ValueError, match='does not hold the days of the output'):
        site_rebuild.write_product(product, tmp_path/'new.nc', fields.isel(time=slice(19, None)), {})
    for outside in (len(calendar), -1):
        with pytest.raises(ValueError, match='outside the product calendar'):
            site_rebuild.write_product(product, tmp_path/'new.nc', fields, {}, first_day=outside)
    assert not (tmp_path/'new.nc').exists()
