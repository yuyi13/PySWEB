"""
Script: test_site_calibration_workflow.py
Objective: Verify that a site calibration record, the wilting-point threshold base and the precipitation settings pass through the configuration, the native workflow, the site workflow identity and the rebuild of a package.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-19
Last updated: 2026-12-19
Inputs: Small synthetic UTM retrieval product, geographic rain and custom hydraulic data; the synthetic package of test_site_rebuild.
Outputs: Pytest assertions.
Usage: python -m pytest tests/workflows/test_site_calibration_workflow.py
Dependencies: numpy, pandas, pytest, rasterio, xarray, pysweb
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio import Affine
from rasterio.warp import transform_bounds

from pathlib import Path

from pysweb import site_rebuild
from pysweb.site_workflow import external_inputs, science_identity
from pysweb.swb.formulation import FORMULATION_VERSION, SITE_CALIBRATION_VERSION, canonical_id
from pysweb.workflow import load_config, run_config
from tests.io.test_native_grids import raster
from tests.workflows.test_site_rebuild import footprint, seal, write_package


def site_record(folder, name="site-calibration.json", **changes):
    content = dict(schema_version=SITE_CALIBRATION_VERSION, formulation_version=FORMULATION_VERSION, site="site",
                   porosity_factor=1.1, extraction_threshold_factor=.7, diffusivity_scale="retention-curve")
    content.update(changes)
    content["artifact_id"] = canonical_id(content)
    path = folder / name
    path.write_text(json.dumps(content))
    return path, content


def prepared(tmp_path, product="gsmap-v8-gauge-adjusted"):
    """Inputs of a small native run without calibration: retrieval product, rain with a product name, soil."""
    config = {'run': {'name': 'native', 'root': str(tmp_path), 'start': '2020-01-01', 'end': '2020-01-06', 'workers': 1,
                      'state_timing': 'start', 'grid_mode': 'native', 'sensors': ['LC08', 'LC09'], 'holdout_start': '2020-01-05'},
              'soil': {'source': 'custom'}, 'calibration': {'enabled': False}, 'model': {}, 'ssebop': {},
              'forcing': {'precipitation': {'product': 'gsmap-v8-gauge-adjusted', 'effective_rainfall': 'none'}}}
    base = tmp_path / 'native'
    (base / 'ssebop').mkdir(parents=True)
    (base / 'inputs/met/era5land/stack').mkdir(parents=True)
    grid = raster(np.ones((120, 120)), Affine(30, 0, 498200, 0, -30, 6101800))
    final_grid = grid.isel(y=slice(55, 65), x=slice(55, 65))
    config['run']['extent'] = list(transform_bounds(grid.rio.crs, 'EPSG:4326', *final_grid.rio.bounds(), densify_pts=21))
    dates = pd.date_range('2020-01-01', '2020-01-06')
    daily = grid.expand_dims(time=dates)
    seb = xr.Dataset({'ET': daily * 2, 'E_t': daily * 1.3, 'E_s': daily * .7, 'ndvi_interp': daily * .65, 'f_t': daily * .65,
                      'elevation': grid * 100})
    seb.rio.write_crs(grid.rio.crs).rio.write_transform(grid.rio.transform()).to_netcdf(
        base / 'ssebop/et_daily_ssebop_2020-01-01_2020-01-06.nc')
    geographic = raster(np.ones((4, 4)), Affine(.008983152841195215, 0, 8.982, 0, -.008983152841195215, 55.064), 'EPSG:4326')
    source = geographic.rename({'y': 'lat', 'x': 'lon'}).rio.set_spatial_dims(x_dim='lon', y_dim='lat')
    rain = (source * 5).expand_dims(time=pd.date_range('2020-01-01', '2020-01-31')).rename('precipitation')
    # Heavy rain on one day, so that the Smith factor and the storage bounds would act.
    rain = rain.where(rain.time != np.datetime64('2020-01-03'), 400.)
    rain.attrs.update(units='mm day-1', product=product)
    rain.to_netcdf(base / 'inputs/met/era5land/stack/precipitation_daily_2020-01-01_2020-01-31.nc')
    fields = {'porosity': (.45, 'm3 m-3'), 'wilting_point': (.12, 'm3 m-3'), 'available_water_capacity': (.2, 'm3 m-3'),
              'b_coefficient': (4.5, '1'), 'conductivity_sat': (8., 'mm day-1')}
    soil = xr.Dataset()
    for name, (value, units) in fields.items():
        soil[name] = (source * value).expand_dims(layer=[1, 2])
        soil[name].attrs.update(units=units, layer_bottoms_mm=[50., 200.])
    soil = soil.assign_coords(layer_depth=('layer', [50., 200.])).rio.write_crs('EPSG:4326')
    soil.to_netcdf(base / 'inputs/soil.nc')
    config['soil']['file'] = str(base / 'inputs/soil.nc')
    return config, base


def test_native_workflow_runs_default_and_site_scenarios(tmp_path):
    config, base = prepared(tmp_path)
    path, content = site_record(tmp_path)
    config['model'].update(extraction_threshold='wilting-point', site_calibration_file=str(path))
    run_config(config, stages=['preprocess', 'run'])
    with xr.open_dataset(base / 'products/SWEB_RZSM.nc', decode_coords='all') as result:
        assert result.attrs['scenarios'] == 'default,calibrated'
        assert {'rzsm_default', 'rzsm_calibrated', 'diffusivity_length_calibrated'} <= set(result.data_vars)
        # All of the rain enters the soil column.
        np.testing.assert_array_equal(result.effective_precipitation.values, result.precipitation.values)
        assert result.effective_precipitation.attrs['method'].startswith('none')
        assert result.attrs['effective_rainfall_method'].endswith('none: equal to the daily precipitation')
        assert result.attrs['extraction_threshold_default'] == 'wilting-point'
        assert result.attrs['site_calibration_id_calibrated'] == content['artifact_id']
        assert result.attrs['porosity_factor_calibrated'] == 1.1
        assert result.attrs['extraction_threshold_factor_calibrated'] == .7
        assert 'porosity_factor_default' not in result.attrs and result.attrs['diffusivity_factor_default'] == 1500.
        assert not np.allclose(result.rzsm_default, result.rzsm_calibrated)
        # The wider storage of the site scenario holds more of the heavy rain than the mapped porosity allows.
        assert float(result.rzsm_calibrated.max()) > .45 + 1e-4 and float(result.rzsm_default.max()) <= .45 + 1e-6
        for scenario in ('default', 'calibrated'):
            assert float(np.abs(result[f'balance_residual_{scenario}']).max()) < 1e-5
    acceptance = json.loads((base / 'simulation-acceptance.json').read_text())
    assert acceptance['passed'] and set(acceptance['scenarios']) == {'default', 'calibrated'}


def test_native_workflow_keeps_the_smith_factor_by_default(tmp_path):
    config, base = prepared(tmp_path)
    del config['forcing']['precipitation']['effective_rainfall']
    run_config(config, stages=['preprocess', 'run'])
    with xr.open_dataset(base / 'products/SWEB_RZSM.nc') as result:
        assert result.attrs['scenarios'] == 'default'
        assert float(result.effective_precipitation.sum()) < float(result.precipitation.sum())
        assert result.effective_precipitation.attrs['method'].startswith('Smith (1992)')
        assert result.attrs['effective_rainfall_method'] == 'Precomputed from preprocessing using Smith (1992) CROPWAT monthly method'
        assert 'extraction_threshold_default' not in result.attrs


def test_named_product_must_be_the_one_of_the_file(tmp_path):
    config, base = prepared(tmp_path, product='era5-land')
    with pytest.raises(ValueError, match="states product 'era5-land'"):
        run_config(config, stages=['preprocess'])


def write_toml(tmp_path, model='', forcing='', calibration='enabled = false'):
    path = tmp_path / 'config.toml'
    path.write_text(f'''[run]
name = "site"
root = "{tmp_path}"
start = "2020-01-01"
end = "2020-12-31"
extent = [9.0, 55.0, 9.1, 55.1]
grid_mode = "native"
holdout_start = "2020-07-01"

[soil]
source = "custom"

[calibration]
{calibration}

[model]
{model}
{forcing}
''')
    return path


def test_configuration_checks_the_new_settings(tmp_path):
    record, _ = site_record(tmp_path)
    good = load_config(write_toml(tmp_path, 'extraction_threshold = "wilting-point"\nsite_calibration_file = "site-calibration.json"',
                                  '[forcing.precipitation]\nproduct = "gsmap-v8-gauge-adjusted"\neffective_rainfall = "none"'))
    # A relative path is taken from the folder of the configuration.
    assert good['model']['site_calibration_file'] == str(record.resolve())
    assert good['forcing']['precipitation'] == dict(product='gsmap-v8-gauge-adjusted', effective_rainfall='none')
    for model, forcing, calibration, message in [
            ('extraction_threshold = "other"', '', 'enabled = false', 'extraction_threshold'),
            ('', '[forcing.precipitation]\neffective_rainfall = "half"', 'enabled = false', 'effective_rainfall'),
            ('', '[forcing.precipitation]\nscale = 2', 'enabled = false', 'Unknown forcing.precipitation'),
            ('site_calibration_file = "site-calibration.json"', '', 'enabled = true\nstart = "2020-02-01"\nend = "2020-06-30"',
             'enabled calibration'),
            ('extraction_threshold = "wilting-point"', '', 'enabled = true\nstart = "2020-02-01"\nend = "2020-06-30"',
             'enabled calibration')]:
        with pytest.raises(ValueError, match=message):
            load_config(write_toml(tmp_path, model, forcing, calibration))


def test_site_calibration_enters_the_identity_through_its_content(tmp_path):
    package, plan, _ = write_package(tmp_path)
    first, _ = site_record(tmp_path)
    moved, _ = site_record(tmp_path, name='copy.json')
    other, _ = site_record(tmp_path, name='other.json', porosity_factor=1.2)
    def with_record(path):
        changed = copy.deepcopy(plan)
        changed['config_values']['model']['site_calibration_file'] = str(path)
        return changed
    assert science_identity(with_record(first)) != science_identity(plan)
    assert science_identity(with_record(first)) == science_identity(with_record(moved))
    assert science_identity(with_record(first)) != science_identity(with_record(other))
    # The record is one of the inputs whose content a stage receipt binds.
    assert first in external_inputs(with_record(first)) and first not in external_inputs(plan)
    for key, value in [('extraction_threshold', 'wilting-point')]:
        changed = copy.deepcopy(plan)
        changed['config_values']['model'][key] = value
        assert science_identity(changed) != science_identity(plan)
    changed = copy.deepcopy(plan)
    changed['config_values']['forcing']['precipitation'] = dict(product='gsmap-v8-gauge-adjusted', effective_rainfall='none')
    assert science_identity(changed) != science_identity(plan)


def test_rebuild_admits_another_rain_input_and_the_model_options(tmp_path):
    package, plan, _ = write_package(tmp_path)
    record, _ = site_record(tmp_path)
    changed = copy.deepcopy(plan)
    changed['config_values']['model'].update(extraction_threshold='wilting-point', site_calibration_file=str(record))
    changed['config_values']['forcing']['precipitation'] = dict(product='gsmap-v8-gauge-adjusted', effective_rainfall='none')
    assert len(site_rebuild.acquire(changed)) == 3
    # Settings of the retrieval and of the model that a rebuild does not cover are still refused.
    for section, key, value in [('model', 'root_beta', .97), ('model', 'diff_factor', 900.)]:
        other = copy.deepcopy(changed)
        other['config_values'][section][key] = value
        with pytest.raises(ValueError, match='more than the reconstruction partition'):
            site_rebuild.acquire(other)


def test_rebuild_of_a_rebuilt_package_finds_the_footprint_of_its_retrieval(tmp_path, monkeypatch):
    """The plan of a rebuilt package no longer says that the reference was derived; the stored demand decides."""
    package, plan, _ = write_package(tmp_path)
    wide = footprint(package, monkeypatch)
    calls = []

    def demand(plan, reference_cells, dates):
        calls.append(reference_cells)
        # Only the retrieval over the reference cells gives the stored demand.
        return wide if reference_cells else wide + np.float32(.001)

    monkeypatch.setattr(site_rebuild, 'footprint_demand', demand)
    site_rebuild.acquire(plan)
    site_rebuild.retrieve(plan)
    first = json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())
    assert calls == [True] and first['reference_cell_footprint'] is True
    # A package rebuilt by an earlier version: a plan without the key and a rebuild record without the fact.
    old_plan = json.loads((package/'provenance/site_plan.json').read_text())
    old_plan.pop('derive_physical_reference')
    old_plan['rebuild_from_package'] = dict(package='earlier', output_manifest_sha256='earlier')
    (package/'provenance/site_plan.json').write_text(json.dumps(old_plan))
    (package/'provenance/forcing-rebuild.json').write_text(json.dumps(dict(passed=True)))
    seal(package)
    plan['rebuild_from_package']['output_manifest_sha256'] = site_rebuild.sha256(package/'provenance/output_manifest.json')
    calls.clear()
    site_rebuild.retrieve(plan)
    assert calls == [True] and json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())['reference_cell_footprint'] is True
    # The other footprint is tried when the first does not give the stored demand.
    monkeypatch.setattr(site_rebuild, 'footprint_demand',
                        lambda plan, reference_cells, dates: (calls.append(reference_cells), wide + np.float32(.001) if reference_cells else wide)[1])
    calls.clear()
    site_rebuild.retrieve(plan)
    assert calls == [True, False] and json.loads((Path(plan['base'])/'forcing-rebuild.json').read_text())['reference_cell_footprint'] is False
    # A package whose record states the footprint is rebuilt with that footprint only.
    (package/'provenance/forcing-rebuild.json').write_text(json.dumps(dict(passed=True, reference_cell_footprint=True)))
    seal(package)
    plan['rebuild_from_package']['output_manifest_sha256'] = site_rebuild.sha256(package/'provenance/output_manifest.json')
    calls.clear()
    with pytest.raises(ValueError, match='reference demand'):
        site_rebuild.retrieve(plan)
    assert calls == [True]
    # A plain package without the plan key was retrieved over the run extent.
    (package/'provenance/forcing-rebuild.json').unlink()
    old_plan.pop('rebuild_from_package')
    (package/'provenance/site_plan.json').write_text(json.dumps(old_plan))
    seal(package)
    plan['rebuild_from_package']['output_manifest_sha256'] = site_rebuild.sha256(package/'provenance/output_manifest.json')
    calls.clear()
    site_rebuild.retrieve(plan)
    assert calls == [False]
