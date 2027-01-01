"""
Script: workflow_native.py
Objective: Orchestrate native downloads, GSSM calibration and shared Landsat-grid products.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2027-01-01
Inputs: Validated workflow configuration and selected execution stages.
Outputs: Two final NetCDFs, coarse calibration inputs, parameters and grid checks.
Usage: pysweb workflow --config pipeline/global/workflow.toml
Dependencies: pandas, pyproj, rasterio, xarray, pysweb
"""
from pathlib import Path
import json
import re
import pandas as pd
from rasterio.warp import transform_bounds
from pysweb.contracts import month_bounds
from pysweb.io.grids import open_template, subset_template, centered_template
from pysweb.io.products import crop_product, assert_identical_grids
from pysweb.io.provenance import atomic_json
from pysweb.ssebop.quality import validate_cross_sensor
from pysweb.swb.spinup import enabled_spinup


def buffered_extent(extent, metres):
    """A download envelope only: actual grids always come from source metadata."""
    lon, lat = (extent[0]+extent[2])/2, (extent[1]+extent[3])/2
    if not -80 < lat < 84:
        raise ValueError('Landsat UTM workflow requires an AOI between 80 S and 84 N')
    zone = min(60, max(1, int((lon+180)//6)+1))
    crs = f'EPSG:{32600+zone if lat >= 0 else 32700+zone}'
    left,bottom,right,top = transform_bounds('EPSG:4326',crs,*extent,densify_pts=21)
    return list(transform_bounds(crs,'EPSG:4326',left-metres,bottom-metres,
                                 right+metres,top+metres,densify_pts=21))


def _cached_scene_files(directory, sensors, start, end, pattern='*.tif'):
    """Apply the selected sensors even when a reused cache contains older missions."""
    from pysweb.ssebop.api import list_landsat_files, filter_landsat_files_by_date, parse_date_from_filename
    files = filter_landsat_files_by_date(list_landsat_files(str(directory), pattern), f'{start} to {end}')
    ranked = []
    priority = ('LC09', 'LC08', 'LE07', 'LT05')
    for path in files:
        match = re.search(r'(?:^|_)(LC08|LC09|LE07|LT05)(?=_|\.)', Path(path).name)
        if not match:
            raise ValueError(f'Cannot identify Landsat sensor in {Path(path).name}; provide an explicit landsat.manifest_file')
        sensor = match.group(1)
        if sensor in sensors:
            ranked.append((parse_date_from_filename(path), priority.index(sensor), str(path)))
    selected = {}
    for date, _, path in sorted(ranked):
        selected.setdefault(date, path)
    if not selected:
        raise ValueError('No cached Landsat scenes match run.sensors and the requested dates')
    return list(selected.values())


def holdout_protocol(config, boundary):
    """Whether a run follows the protocol of a development and a holdout period.

    A repeated spin-up and every [forcing] setting but the rain settings belong to that protocol. The table
    [forcing.precipitation] alone names the rain product and the rain rule, which need no such period: a run
    with that table alone follows the protocol only where it has a development boundary.
    """
    forcing = config.get('forcing') or {}
    return bool(enabled_spinup(config.get('spinup')) or set(forcing) - {'precipitation'}
                or (forcing and boundary is not None))


def rain_rule(config):
    """Rain rule of a run: the configured one; in a run at a point, all rain enters the soil by default.

    None leaves the choice to the preprocessing, whose default is the monthly reduction of Smith (1992).
    """
    stated = (config.get('forcing') or {}).get('precipitation', {}).get('effective_rainfall')
    return stated or ('none' if 'point' in config['run'] else None)


# Names of the rain products in configurations and records.
ERA5_LAND = 'era5-land'


def names_own_rain(config):
    """Whether a run names its own precipitation file, as the station workflow does."""
    return bool((config.get('forcing') or {}).get('retrieval', {}).get('meteorology_files', {}).get('precipitation'))


def rain_product(config):
    """Rain product of a run.

    A run that names its own precipitation file, as the station workflow does, has the product of that file,
    named or not. Every other run takes GSMaP unless the configuration names the rain of ERA5-Land.
    """
    from pysweb.met.gsmap import PRODUCT
    named = (config.get('forcing') or {}).get('precipitation', {}).get('product')
    if names_own_rain(config):
        return named
    return named or PRODUCT


# Choices of model.dry_bound, in the words of a configuration. A run that names none takes the first.
DRY_BOUNDS = ('aridity', 'half-wilting-point', 'gssm1km', 'wilting-point')


def configured_study(config):
    """Whether a run belongs to a configured study, as the station workflow and the protocols write them.

    Such a run has forcing settings beyond those of the rain, a repeated spin-up or a site calibration record.
    Its compute stages may run without a connection, and it states its dry bound by a reference record.
    """
    forcing = config.get('forcing') or {}
    return bool(enabled_spinup(config.get('spinup')) or set(forcing) - {'precipitation'}
                or config.get('model', {}).get('site_calibration_file'))


def chosen_dry_bound(config):
    """The dry bound of a run, in the words of model.dry_bound.

    A run on the native grid that names none takes the aridity rule. Three kinds of run state their bound in
    another way and have no such word: a run with a reference record or with the wilting point as its threshold,
    a run of a configured study, whose record the study makes, and a run on the legacy grid. Without a record,
    such a run takes the dry factor of the package (pysweb.swb.formulation.DEFAULT_DRY_FACTOR).
    """
    model = config.get('model', {})
    if config['run'].get('grid_mode', 'native') != 'native':
        return None
    if model.get('dry_bound'):
        return model['dry_bound']
    if (model.get('reference_file') or model.get('extraction_threshold', 'reference') != 'reference'
            or configured_study(config)):
        return None
    return DRY_BOUNDS[0]


def derives_dry_bound(config):
    """Whether the preprocess stage writes the record of the dry bound: for the aridity rule and for GSSM1km."""
    return chosen_dry_bound(config) in ('aridity', 'gssm1km')


def recorded_dry_bound(record, config, grid=None):
    """The record of the dry bound that the preprocess stage wrote, if it belongs to this configuration.

    The record has to be of the bound that the configuration names, unchanged since it was written, and made for
    this run: its name and its place, the point of a run at a point or the area of `grid`, and for the aridity
    rule the stated index or the read of the map.
    """
    from pysweb.io.provenance import sha256
    chosen, made, run = chosen_dry_bound(config), Path(record).parent/'derivation.json', config['run']
    if not Path(record).exists() or not made.exists():
        raise FileNotFoundError(f'{record}: the preprocess stage writes the dry bound of the run. Run that stage '
                                f'first, or name a bound that needs no record: model.dry_bound = "half-wilting-point" '
                                f'or "wilting-point"')
    try:
        derivation, written = json.loads(made.read_text()), json.loads(Path(record).read_text())
    except ValueError:
        derivation, written = {}, {}
    if 'point' in run:
        same_place = derivation.get('point') == [float(value) for value in run['point']]
    else:
        # The area as the stage wrote it and as the product holds it, up to the rounding of a stored coordinate.
        bounds = derivation.get('area_bounds')
        same_place = (derivation.get('area_crs') == str(grid.rio.crs) and isinstance(bounds, list) and len(bounds) == 4
                      and all(abs(float(a) - float(b)) <= 1e-6 for a, b in zip(bounds, grid.rio.bounds())))
    stated = config.get('model', {}).get('aridity_index')
    same = (derivation.get('bound') == chosen and derivation.get('reference_sha256') == sha256(record)
            and written.get('site') == run['name'] and same_place)
    if same and chosen == 'aridity':
        # A stated index and an index read from the map are 2 requests, as are 2 stated indices.
        same = derivation.get('request', {}).get('stated_index') == (None if stated is None else float(stated))
    if not same:
        raise ValueError(f'{record} was written for another dry bound, another place or another run than this '
                         f'configuration names; run the preprocess stage again')
    return Path(record)


def dry_bound_in_words(config, base):
    """The dry bound of the upper soil of a run, for the plan."""
    model = config.get('model', {})
    chosen = chosen_dry_bound(config)
    record = Path(base)/'dry_bound'/'reference.json'
    place = 'in the square that holds the point' if 'point' in config['run'] else 'over the area of the run'
    if chosen == 'aridity':
        if model.get('aridity_index') is not None:
            from pysweb.swb.formulation import aridity_dry_factor
            return (f"aridity rule, from the stated aridity index of {float(model['aridity_index']):g} "
                    f"(dry factor {aridity_dry_factor(model['aridity_index']):g}); record in {record}")
        return f"aridity rule, from the Global Aridity Index {place}; record in {record}"
    if chosen == 'gssm1km':
        return f"GSSM1km of 2000 to 2020 {place}; record in {record}"
    if chosen == 'wilting-point' or model.get('extraction_threshold', 'reference') != 'reference':
        return 'wilting point'
    if model.get('reference_file'):
        return f"reference record {model['reference_file']}"
    return 'half the wilting point in the upper soil'


def native_plan(config, stages):
    run, calibration = config['run'], config.get('calibration', {})
    start, end = pd.Timestamp(run['start']), pd.Timestamp(run['end'])
    modern_sensors = set(run.get('sensors', ['LC08', 'LC09'])) <= {'LC08', 'LC09'}
    if modern_sensors and start < pd.Timestamp('2013-01-01'):
        raise ValueError('Landsat 8/9 runs start in 2013 or later; explicitly select LT05/LE07 for earlier simulations')
    enabled = bool(calibration.get('enabled', False))
    default_scoring_start = pd.Timestamp('2014-01-01') if modern_sensors and start.year == 2013 else start
    first = pd.Timestamp(calibration.get('start', default_scoring_start))
    last = pd.Timestamp(calibration.get('end', end))
    if enabled and not start <= first <= last <= end:
        raise ValueError('Native calibration dates must lie within run.start/end; 2013 is initialization by default for Landsat 8/9. Set calibration.start explicitly to override')
    holdout = pd.Timestamp(run['holdout_start']) if run.get('holdout_start') else None
    if enabled and holdout is not None and last >= holdout:
        raise ValueError('Calibration must end before holdout_start')
    climate = config.get('ssebop', {})
    boundary = last if enabled else (holdout-pd.Timedelta(days=1) if holdout is not None else None)
    if boundary is not None and climate.get('climatology_end') and pd.Timestamp(climate['climatology_end']) > boundary:
        raise ValueError('SSEBop climatology cannot include dates after the development boundary')
    if boundary is not None and boundary < start:
        raise ValueError('The run must include development meteorology before the holdout boundary')
    if run.get('processing_buffer_m',14400) < 0:
        raise ValueError('processing_buffer_m must be non-negative')
    if calibration.get('sm_res') is not None:
        raise ValueError('Native calibration uses the GSSM affine grid; remove calibration.sm_res')
    if calibration.get('objective', 'cell') != 'cell':
        raise ValueError('Native calibration requires the area-weighted cell-day objective')
    if config.get('model',{}).get('nan_to_zero'):
        raise ValueError('Native workflow preserves missing forcing; nan_to_zero would change calibration/run semantics')
    spinup = enabled_spinup(config.get('spinup'))
    compact = bool(spinup and 'source_years' in spinup)
    compact_metadata = None
    if spinup:
        from pysweb.swb.spinup import cycle_indices
        if not boundary:
            raise ValueError('Configured spin-up requires an explicit development boundary')
        if compact:
            from pysweb.swb.spinup import source_block
            _, compact_metadata = source_block(pd.date_range(start, end), spinup)
            if not enabled and 'start' not in calibration:
                first = pd.Timestamp(compact_metadata['scoring_start_minimum'])
            if first < pd.Timestamp(compact_metadata['scoring_start_minimum']):
                raise ValueError('Scoring must begin after the retained spin-up source block')
            if pd.Timestamp(compact_metadata['scoring_start_minimum']) > boundary:
                raise ValueError('Spin-up source years must precede the development boundary')
        else:
            cycle_indices(pd.date_range(start, end), start, spinup['repeats'], spinup['source_year'], boundary)
        if not 0 < spinup['tolerance'] or not 0 < spinup['minimum_fraction'] <= 1:
            raise ValueError('Invalid spin-up acceptance thresholds')
        if spinup.get('convergence_mode', 'wet_dry') not in {'wet_dry', 'field_capacity_cycles'}:
            raise ValueError('Invalid spin-up convergence_mode')
        if spinup.get('convergence_action', 'require') not in {'require', 'record'}:
            raise ValueError('Invalid spin-up convergence_action')
        if run['state_timing'] != 'start':
            raise ValueError('Verified spin-up workflow requires start-of-day states')
    landsat = config.get('landsat', {})
    validate_cross_sensor(landsat.get('cross_sensor', 'none'))
    if 'thermal_screen' in landsat:
        from pysweb.ssebop.preprocessing import validate_thermal_screen
        validate_thermal_screen(landsat['thermal_screen'])
    if landsat.get('gapfill'):
        # With partition "both" the rule may extend into the holdout period: a target and its donors then stay
        # on one side of the development boundary (see prepare_l7), so the boundary itself is still required.
        partition = landsat['gapfill'].get('partition', 'development')
        if partition not in ('development', 'both'):
            raise ValueError('Gap-fill partition must be development or both')
        if not boundary or (partition == 'development' and pd.Timestamp(landsat['gapfill']['end']) > boundary):
            raise ValueError('L7 gap-fill donors must end within development')
    if set(config.get('forcing') or {}) - {'precipitation'} and not boundary:
        raise ValueError('Forcing support requires a development boundary')
    analysis_start = first if enabled or compact else default_scoring_start
    if run.get('analysis_start'):
        explicit_start = pd.Timestamp(run['analysis_start'])
        if not start <= explicit_start <= end:
            raise ValueError('analysis_start must lie within run.start/end')
        if (enabled or compact) and explicit_start != analysis_start:
            raise ValueError('analysis_start conflicts with calibration or spin-up scoring')
        if boundary is not None and explicit_start > boundary:
            raise ValueError('analysis_start must precede the holdout boundary')
        analysis_start = explicit_start
    warmup_end = min(end, analysis_start-pd.Timedelta(days=1))
    warmup = [str(start.date()), str(warmup_end.date())] if warmup_end >= start else None
    initialization = dict(initial_state='physical_field_capacity',
        repeated_spinup_enabled=bool(spinup),
        mode='repeated_source_block' if compact else ('repeated_year' if spinup else 'actual_forcing_prefix'),
        actual_start=str(start.date()), warmup_window=warmup,
        analysis_start=str(analysis_start.date()),
        actual_warmup_days=max(0, (warmup_end-start).days+1),
        artificial_warmup_days=(compact_metadata['artificial_days'] if compact
                               else (365*spinup['repeats'] if spinup else 0)),
        interpretation='Field-capacity assumption; actual prefix alone does not establish initial-state independence')
    if compact:
        initialization['repeated_source_block'] = compact_metadata
    if spinup:
        initialization['convergence_action'] = spinup.get('convergence_action', 'require')
        initialization['interpretation'] = (
            'Fixed-duration initialization experiment; inspect convergence receipts before interpreting results'
            if spinup.get('convergence_action') == 'record' else
            'Repeated forcing; convergence must pass the explicitly selected diagnostic')
    base = Path(run['root'])/run['name']
    # What a run without a precipitation file of its own takes for rain and for the dry bound.
    run_settings = {}
    if not names_own_rain(config):
        from pysweb.met.gsmap import FIRST_DAY, LATITUDE_LIMIT, PRODUCT
        product = rain_product(config)
        if product not in (PRODUCT, ERA5_LAND):
            raise ValueError(f"forcing.precipitation.product is {PRODUCT!r} or {ERA5_LAND!r} "
                             "where the run names no precipitation file of its own")
        if product == PRODUCT:
            # A plan made from Python may come without the extent, which the configuration file always carries.
            west, south, east, north = run.get('extent') or (0., 0., 0., 0.)
            if south < -LATITUDE_LIMIT or north > LATITUDE_LIMIT or month_bounds(start, end)[0] < pd.Timestamp(FIRST_DAY):
                raise ValueError(f"GSMaP has rain between {LATITUDE_LIMIT:g} S and {LATITUDE_LIMIT:g} N from {FIRST_DAY}. "
                                 f"For this place or period, name the rain of ERA5-Land: "
                                 f"[forcing.precipitation] product = \"{ERA5_LAND}\"")
        run_settings = {'run_settings': dict(rain_product=product, effective_rainfall=rain_rule(config) or 'smith1992',
                                             dry_bound=dry_bound_in_words(config, base))}
    return {**run_settings, 'stages':list(stages),'run_directory':str(base), 'windows':[[run['start'],run['end']]],
            'calibration_scoring_window':[str(first.date()),str(last.date())] if enabled else None,
            'initialization_window':warmup,
            'initialization':initialization,
            'analysis_window':[str(analysis_start.date()),str(end.date())] if analysis_start <= end else None,
            'calibration_grid':'native GSSM; complete cells covering AOI',
            'output_grid':'selected Landsat native 30 m UTM; shared by SEB and SWB',
            'products':[str(base/'products'/name) for name in
                        ('SSEBop_ET.nc','SWEB_RZSM.nc')+(('point_series.csv',) if 'point' in run else ())],
            'config':config}


def run_native(config, stages, dry_run=False):
    import pysweb
    from pysweb.swb.preprocess import _load_reference_ssm, write_dataarray, GSSM_ASSET
    from pysweb.swb.paired import run_default_and_calibrated

    plan = native_plan(config, stages)
    spinup = enabled_spinup(config.get('spinup'))
    if dry_run:
        return plan
    run, soil = config['run'], config.get('soil', {'source':'openlandmap'})
    calibration = config.get('calibration', {})
    enabled = bool(calibration.get('enabled', False))
    base = Path(plan['run_directory'])
    prepared, internal, products = base/'inputs', base/'ssebop', base/'products'
    coarse, fine = base/'calibration_inputs', base/'run_inputs'
    base.mkdir(parents=True,exist_ok=True)
    atomic_json(base/'resolved-config.json',plan)
    start,end = run['start'],run['end']
    fit_start,fit_end = plan['calibration_scoring_window'] if enabled else (plan['initialization']['analysis_start'],end)
    boundary = fit_end if enabled else (str((pd.Timestamp(run['holdout_start'])-pd.Timedelta(days=1)).date()) if run.get('holdout_start') else None)
    reference = Path(soil.get('reference_file', prepared/'reference_ssm_native.nc'))
    # Where the configuration asks for it, the dry bound is derived in the preprocess stage and read in the run stage.
    dry_bound = base/'dry_bound'/'reference.json' if derives_dry_bound(config) else None
    explicit_rain = config.get('forcing',{}).get('retrieval',{}).get('meteorology_files',{}).get('precipitation')
    product = rain_product(config)
    from pysweb.met.gsmap import PRODUCT as GSMAP
    gsmap_folder = prepared/'met/gsmap'
    protocol = holdout_protocol(config, boundary)
    extent = list(run['extent'])
    if enabled and any(stage in stages for stage in ('prepare','ssebop','preprocess')):
        if not reference.exists():
            if 'reference_file' in soil:
                raise FileNotFoundError(reference)
            reference_extent = buffered_extent(extent, 2500)
            data = _load_reference_ssm(extent=tuple(reference_extent),
                dates=pd.date_range(fit_start,fit_end),reference_ssm_asset=GSSM_ASSET,
                gee_project=run.get('gee_project',''))
            write_dataarray(data,reference)
        reference_grid = subset_template(open_template(reference,soil.get('reference_var','reference_ssm')),extent)
        extent = list(transform_bounds(reference_grid.rio.crs,'EPSG:4326',*reference_grid.rio.bounds(),densify_pts=21))
    download_extent = buffered_extent(extent,run.get('processing_buffer_m',14400))
    met = prepared/'met/era5land/stack'
    period = f'{start} to {end}'
    selection = dict(config.get('landsat', {}))
    # Reflectance conversion also applies when scenes come from the local directory without a manifest.
    cross_sensor = selection.pop('cross_sensor', 'none')
    # The thermal screen is applied by the site workflow, which reads the air temperature of the site. The
    # retrieval stage below does not screen scenes, so it refuses the table instead of ignoring it.
    screened = selection.pop('thermal_screen', None) is not None
    if 'prepare' in stages:
        retrieval = config.get('forcing', {}).get('retrieval')
        if retrieval and selection:
            import os
            from pysweb.io.acquisition import prepare_native_sources
            job_directory = os.environ.get('PBS_JOBFS') or os.environ.get('TMPDIR')
            if not job_directory:
                raise ValueError('Set TMPDIR for bounded temporary meteorology expansion')
            retrieval = dict(retrieval)
            if config.get('ssebop', {}).get('landcover'):
                retrieval['landcover_file'] = config['ssebop']['landcover']
            prepare_native_sources(config['landsat']['manifest_file'],retrieval,
                gee_project=run.get('gee_project',''),job_directory=job_directory)
        else:
            pysweb.ssebop.prepare_inputs(date_range=period,extent=download_extent,
                met_source='era5land',gee_project=run.get('gee_project',''),
                landsat_dir=str(prepared/'landsat'),met_raw_dir=str(prepared/'met/era5land/raw'),
                met_stack_dir=str(met),dem_dir=str(prepared/'dem'),sensors=run['sensors'],
                landcover_file=config.get('ssebop',{}).get('landcover'))
            if product == GSMAP:
                # Rain of GSMaP on its own squares of 0.1 degrees around the run, for whole months as the rain
                # rule needs them. The ERA5-Land files above stay the weather of the ET stage.
                from pysweb.met.gsmap import daily_precipitation
                first_month, last_month = month_bounds(start, end)
                target = gsmap_folder/f'precipitation_daily_{first_month:%Y-%m-%d}_{last_month:%Y-%m-%d}.nc'
                wanted = dict(extent=[float(v) for v in download_extent], start=str(first_month.date()), end=str(last_month.date()))
                record = Path(str(target)+'.record.json')
                stored = json.loads(record.read_text()) if target.exists() and record.exists() else {}
                if any(stored.get(key) != value for key, value in wanted.items()):
                    daily_precipitation(download_extent, first_month, last_month, gsmap_folder, run.get('gee_project',''))
    seb_internal = internal/f'et_daily_ssebop_{start}_{end}.nc'
    seb_final = products/'SSEBop_ET.nc'
    if 'ssebop' in stages:
        if screened:
            raise ValueError('[landsat.thermal_screen] is applied by the site workflow only; '
                             'the retrieval stage of the native workflow does not screen scenes')
        options = {'lst_band':'auto','red_band':'SR_B4','nir_band':'SR_B5','ndvi_band':'ndvi',
                   'reference_et':str(met/f'et_tall_crop_daily_{start}_{end}.nc'),
                   'reference_et_var':'et_tall_crop','et_reference_type':'alfalfa'}
        options.update(config.get('ssebop',{}))
        if options.get('tcold_method', 'worldcover_fano') == 'worldcover_fano':
            retrieval = config.get('forcing', {}).get('retrieval', {})
            options.setdefault('landcover', retrieval.get('landcover_file',
                str(Path(retrieval.get('dem_file', prepared/'dem/nasadem.tif')).parent/'worldcover_v200_2021.tif')))
        if cross_sensor != 'none':
            options['cross_sensor'] = cross_sensor
        if selection:
            from pysweb.ssebop.preprocessing import select_scenes, prepare_l7
            ledger = json.loads(Path(selection['manifest_file']).read_text())
            records = ledger['scenes'] if isinstance(ledger, dict) else ledger
            selected = select_scenes(records, run['sensors'], start, end,
                sensor_windows=selection.get('sensor_windows'), wrs=selection.get('wrs'))
            options['scene_files'] = [r['file'] for r in selected]
            if any(r['sensor'] == 'LE07' for r in selected):
                if not selection.get('gapfill'):
                    raise ValueError('Configured L7 scenes require a verified gapfill protocol')
                rule = selection['gapfill']
                # The pool holds the Landsat 7 targets and the scenes of every mission the rule names as donors.
                donors = select_scenes(records, sorted({'LE07', *rule.get('donor_sensors', ['LE07'])}), rule['start'], rule['end'],
                    sensor_windows=selection.get('sensor_windows'), wrs=selection.get('wrs'))
                options['gapfill_products'] = prepare_l7(donors, base/'l7_preprocessed', rule,
                    development_end=boundary, cross_sensor=cross_sensor)
            atomic_json(base/'selected-scenes.json', dict(scenes=selected, rule='cloud_cover then immutable scene_id'))
        else:
            options['scene_files'] = _cached_scene_files(prepared/'landsat', run['sensors'], start, end,
                options.get('landsat_pattern', '*.tif'))
            atomic_json(base/'selected-scenes.json', dict(files=options['scene_files'],
                sensors=run['sensors'], rule='sensor priority then immutable path; one scene per date'))
        if config.get('forcing', {}).get('reconstruction'):
            options['reconstruction_protocol'] = config['forcing']['reconstruction']
        if boundary:
            options['development_end'] = boundary
            options.setdefault('climatology_start', start)
            options.setdefault('climatology_end', boundary)
        retrieval = config.get('forcing', {}).get('retrieval')
        if retrieval:
            from pysweb.ssebop.scene_protocol import run_scene_workflow
            if not selection:
                raise ValueError('Configured scene protocol requires an immutable scene manifest')
            scene_protocol = {**retrieval, 'development_end': boundary}
            if 'aoi_bounds' in run:
                scene_protocol['support_aoi'] = dict(bounds=run['aoi_bounds'], crs=run['aoi_crs'])
            run_scene_workflow(date_range=period,scene_files=options['scene_files'],
                gapfill_products=options.get('gapfill_products',{}),dem=retrieval['dem_file'],
                output_dir=internal,extent=extent,protocol=scene_protocol,
                cross_sensor=cross_sensor,
                tcold_options={key:value for key,value in options.items() if key.startswith('tcold_') or key == 'landcover'},
                reconstruction=config['forcing']['reconstruction'],workers=run['workers'])
        else:
            pysweb.ssebop.run(date_range=period,landsat_dir=str(prepared/'landsat'),met_dir=str(met),
                dem=str(prepared/'dem/nasadem.tif'),output_dir=str(internal),workers=run['workers'],**options)
    if 'ssebop' in stages or 'preprocess' in stages:
        source_template = open_template(seb_internal,'ET')
        if 'center' in run:
            template = centered_template(source_template, run['center'], run.get('chip_size_m',5100.0))
            atomic_json(base/'chip-window.json', dict(center=run['center'],
                size_m=run.get('chip_size_m',5100.0), bounds=list(template.rio.bounds()),
                crs=str(template.rio.crs), transform=list(template.rio.transform())[:6],
                shape=[template.sizes['y'],template.sizes['x']],
                selection='Nearest fixed-size native pixel window; no resampling'))
        else:
            template = subset_template(source_template,run.get('aoi_bounds',run['extent']),
                extent_crs=run.get('aoi_crs','EPSG:4326'))
        from pyproj import CRS
        import numpy as np
        if not CRS(template.rio.crs).utm_zone or not np.allclose(np.abs(template.rio.resolution()),30,rtol=0,atol=1e-6):
            raise ValueError('SSEBop source must be on a native 30 m Landsat UTM grid')
        crop_product(seb_internal,seb_final,template)
    if 'preprocess' in stages:
        if dry_bound is not None:
            # The dry bound comes first: a run without a connection or without an index stops here, before the
            # work of the stage. A run at a point takes the square of the source that holds the point, a run
            # over an area the squares that its grid touches.
            place = dict(point=run['point']) if 'point' in run else dict(grid=template)
            if chosen_dry_bound(config) == 'gssm1km':
                from pysweb.gssm_bound import derive
                derive(dry_bound.parent, gee_project=run.get('gee_project', ''), name=run['name'], **place,
                       maximum_organic_matter_percent=soil.get('maximum_organic_matter_percent', 8.0))
            else:
                from pysweb.aridity_bound import derive
                derive(dry_bound.parent, gee_project=run.get('gee_project', ''), name=run['name'], **place,
                       aridity_index=config.get('model', {}).get('aridity_index'))
        first,last = month_bounds(start,end)
        soil_args = {'soil_source':soil.get('source','openlandmap')}
        for key in ('file','input_dir','mlcons_dir','layer_bottoms_mm'):
            if key in soil:
                soil_args['soil_'+key] = soil[key]
        if 'maximum_organic_matter_percent' in soil:
            soil_args['openlandmap_maximum_om_percent'] = soil['maximum_organic_matter_percent']
        rain_folder = gsmap_folder if product == GSMAP else met
        rain_file = explicit_rain or str(rain_folder/f'precipitation_daily_{first:%Y-%m-%d}_{last:%Y-%m-%d}.nc')
        rain_settings = config.get('forcing',{}).get('precipitation',{})
        if product == GSMAP and not explicit_rain and not Path(rain_file).exists() and (met/Path(rain_file).name).exists():
            # A folder that was prepared before GSMaP became the rain of this workflow.
            raise FileNotFoundError(f'{rain_file}: this folder holds the rain of ERA5-Land alone. Run the stage prepare '
                                    f'again for the rain of GSMaP, or name the rain of ERA5-Land with '
                                    f'[forcing.precipitation] product = "{ERA5_LAND}"')
        if product and (explicit_rain or Path(rain_file).exists()):
            # A named product, and GSMaP as the default, must be the one the precipitation file states for itself.
            import xarray as xr
            from pysweb.swb.preprocess import resolve_rain_file
            # Preprocessing can read the stack file of the same folder for the run window; check the file it reads.
            read_file = rain_file if config.get('forcing',{}).get('precipitation_qc') else resolve_rain_file(rain_file, first, last)
            with xr.open_dataset(read_file) as source:
                stated = source.precipitation.attrs.get('product')
            # The files of the ERA5-Land download state no product.
            if stated != product and not (product == ERA5_LAND and stated is None and not explicit_rain):
                raise ValueError(f"Precipitation file states product {stated!r}, configuration names {product!r}")
        if config.get('forcing',{}).get('precipitation_qc'):
            import xarray as xr
            from pysweb.forcing import precipitation_qc
            from pysweb.io.provenance import atomic_netcdf, input_manifest, save_output_manifest
            with xr.open_dataset(rain_file,decode_coords='all') as source:
                corrected,quality = precipitation_qc(source.precipitation.load(),**config['forcing']['precipitation_qc'])
            atomic_json(base/'precipitation-quality.json',quality)
            if not quality['passed']:
                raise ValueError('Native precipitation annual correction limit exceeded')
            corrected_path = prepared/'precipitation_corrected.nc'
            atomic_netcdf(corrected,corrected_path)
            save_output_manifest(corrected_path,input_manifest(config['forcing']['precipitation_qc'],[rain_file]))
            rain_file = str(corrected_path)
        common = dict(start_date=start,extent=run['extent'],gee_project=run.get('gee_project'),
            rain_file=rain_file,rain_var='precipitation',
            **({'effective_rainfall':rain_rule(config)} if rain_rule(config) else {}),
            et_file=str(seb_internal),et_var='ET',soil_evaporation_var='E_s',transpiration_var='E_t',
            native_cache_dir=str(prepared/'soil_native'),workers=run['workers'],**soil_args)
        if 'center' in run:
            common.update(template_extent=list(template.rio.bounds()),template_extent_crs=str(template.rio.crs))
        elif 'aoi_bounds' in run:
            common.update(template_extent=run['aoi_bounds'],template_extent_crs=run['aoi_crs'])
        if enabled:
            pysweb.swb.preprocess(**common,end_date=fit_end,grid_mode='reference',output_dir=str(coarse),
                reference_file=str(reference),reference_var=soil.get('reference_var','reference_ssm'))
        pysweb.swb.preprocess(**common,end_date=end,grid_mode='landsat',grid_template=str(seb_final),
            grid_template_var='ET',output_dir=str(fine),skip_reference_ssm=True)
        if protocol:
            from pysweb.workflow_protocol import write_support
            if enabled:
                write_support(coarse, start, fit_end, boundary)
                if config.get('model', {}).get('reference_file'):
                    from pysweb.swb.references import freeze_prepared_support
                    freeze_prepared_support(coarse, config['model']['reference_file'])
            write_support(fine, start, end, boundary)

    def forcing(directory,last,projected=False):
        tag = f'{start.replace("-","")}_{last.replace("-","")}'
        return dict(effective_precip=str(directory/f'effective_precip_daily_{tag}.nc'),
            et=str(directory/f'et_daily_{tag}.nc'),transpiration=str(directory/f'transpiration_daily_{tag}.nc'),
            ndvi=str(directory/f'ndvi_daily_{tag}.nc'),soil_dir=str(directory),date_range=[start,last],
            lat_dim='y' if projected else 'lat',lon_dim='x' if projected else 'lon',
            state_timing=run['state_timing'],workers=run['workers'])

    def initialize(directory, last, projected=False):
        from pysweb.workflow_protocol import initialize_inputs, initialized_forcing
        peers = [Path(p)/directory.name for p in config.get('forcing', {}).get('peer_runs', [])]
        record, mask = initialize_inputs(directory, start, last, fit_start, boundary, spinup, peers)
        arguments = initialized_forcing(record, directory, workers=run['workers'],
                                        state_timing=run['state_timing'], projected=projected)
        return record, mask, arguments

    calibration_file = base/'calibration.csv'
    model = dict(config.get('model',{}))
    # A site calibration record defines the calibrated scenario of the run stage only.
    site_calibration = model.pop('site_calibration_file', None)
    if site_calibration and enabled and {'calibrate','benchmark','run'} & set(stages):
        # The site workflow enables the calibration grid for preprocessing alone; only a fit or a run would mix the two.
        raise ValueError('A site calibration record cannot be combined with an enabled calibration')
    # model.dry_bound is a word of the workflow; the soil water balance takes a threshold and a record.
    chosen_bound = model.pop('dry_bound', None)
    model.pop('aridity_index', None)
    if chosen_bound == 'wilting-point':
        model['extraction_threshold'] = 'wilting-point'
    # The acceptance of a fit is bound to the reference of the run, also where the workflow wrote that record.
    identity_config = config
    if dry_bound is not None and {'calibrate', 'benchmark', 'run'} & set(stages):
        grid = None
        if 'point' not in run and dry_bound.exists() and seb_final.exists():
            # The area of the run, as the product of the ET stage holds it on its grid.
            grid = open_template(seb_final, 'ET')
        elif 'point' not in run and dry_bound.exists():
            raise FileNotFoundError(f'{seb_final}: the preprocess stage writes the ET product on the grid of the run')
        model['reference_file'] = str(recorded_dry_bound(dry_bound, config, grid))
        identity_config = {**config, 'model': {**config.get('model', {}), 'reference_file': model['reference_file']}}
    if boundary:
        model['ndvi_reference_end'] = boundary
    if ('calibrate' in stages or 'benchmark' in stages) and enabled:
        options = {key:value for key,value in calibration.items() if key not in {'enabled','start','end','serial_polish'}}
        options['objective'] = 'cell'
        options['spinup_days'] = max(int(options.get('spinup_days',0)),(pd.Timestamp(fit_start)-pd.Timestamp(start)).days)
        for key in ('reference_file','max_root_depth','drainage_slope','drainage_upper_limit','drainage_lower_limit','supply_tau_days',
                    'use_ndvi_root_depth','ndvi_reference_end'):
            if key in model:
                options[key] = model[key]
        tag = f'{start.replace("-","")}_{fit_end.replace("-","")}'
        args = forcing(coarse,fit_end)
        reference_path = str(coarse/f'reference_ssm_daily_{tag}.nc')
        if protocol:
            record, mask, args = initialize(coarse, fit_end)
            reference_path = record['files']['reference_ssm'][0]
            options['spinup_days'] = record['spinup_days']
            if spinup:
                from pysweb.workflow_protocol import convergence_gate, default_parameters
                defaults = default_parameters(model)
                convergence_gate(coarse,record,mask,defaults,spinup,'default',model,workers=run['workers'])
        if 'benchmark' in stages:
            pysweb.swb.calibrate(**args,reference_ssm=reference_path,
                output=str(calibration_file),benchmark_output=base/'calibration-benchmark.json',**options)
        if 'calibrate' in stages:
            if calibration.get('serial_polish'):
                options['no_polish'] = True
                de_file = base/'calibration_de.csv'
                pysweb.swb.calibrate(**args,reference_ssm=reference_path,output=str(de_file),**options)
                serial_args = {**args, 'workers': 1}
                pysweb.swb.calibrate(**serial_args,reference_ssm=reference_path,output=str(calibration_file),
                                    polish_file=de_file,**options)
            else:
                pysweb.swb.calibrate(**args,reference_ssm=reference_path,output=str(calibration_file),**options)
            if spinup:
                parameters = pd.read_csv(calibration_file, float_precision="round_trip").iloc[0]
                values = {k:float(parameters[k]) for k in ('diff_factor','root_beta')}
                convergence_gate(coarse,record,mask,values,spinup,'calibrated',model,workers=run['workers'])
            if protocol:
                from pysweb.workflow_protocol import reproduce_calibration, calibration_identity
                reproduction = reproduce_calibration(coarse,record,mask,args,model,calibration_file,
                    surface_depth=calibration.get('surface_depth',50.))
                reproduction['accepted_input_identity'] = calibration_identity(identity_config, coarse)
                atomic_json(base/'calibration-acceptance.json',reproduction)
    if 'run' in stages:
        if protocol and enabled:
            from pysweb.io.provenance import sha256
            from pysweb.workflow_protocol import calibration_identity
            acceptance = json.loads((base/'calibration-acceptance.json').read_text())
            if not acceptance['passed'] or acceptance['calibration_sha256'] != sha256(calibration_file):
                raise ValueError('Calibration acceptance missing or stale')
            current = calibration_identity(identity_config, coarse)
            if acceptance['accepted_input_identity']['fingerprint'] != current['fingerprint']:
                raise ValueError('Calibration inputs, paired support, settings or software changed since acceptance')
        tag = f'{start.replace("-","")}_{end.replace("-","")}'
        args = forcing(fine,end,True)
        rain = str(fine/f'rain_daily_{tag}.nc')
        evaporation = (str(fine/f'soil_evaporation_daily_{tag}.nc'),'E_s')
        mask = None
        if protocol:
            record, mask, args = initialize(fine, end, True)
            rain = record['files']['precipitation'][0]
            evaporation = record['files']['E_s']
            if spinup:
                from pysweb.workflow_protocol import convergence_gate, default_parameters
                defaults = default_parameters(model)
                convergence_gate(fine,record,mask,defaults,spinup,'default',model,workers=run['workers'])
                if enabled:
                    parameters = pd.read_csv(calibration_file, float_precision="round_trip").iloc[0]
                    values = {k:float(parameters[k]) for k in defaults}
                    convergence_gate(fine,record,mask,values,spinup,'calibrated',model,workers=run['workers'])
        output = run_default_and_calibrated(**args,**model, precip=rain,output_dir=str(products),
            output_file='SWEB_with_spinup.nc' if spinup and 'source_years' not in spinup else 'SWEB_RZSM.nc',
            calibration_file=calibration_file if enabled else None,
            site_calibration_file=site_calibration,
            initialization=plan['initialization'],
            auxiliary_inputs={'soil_evaporation_forcing':evaporation})
        if spinup and 'source_years' not in spinup:
            from pysweb.workflow_protocol import trim_initialization
            output = trim_initialization(output, products/'SWEB_RZSM.nc', start)
        if protocol:
            from pysweb.evaluation import validate_simulation
            numerical = validate_simulation(output,mask,development_end=boundary)
            atomic_json(base/'simulation-acceptance.json',numerical)
            if not numerical['passed']:
                raise ValueError('Simulation validity/budget acceptance failed')
        if config.get('evaluation'):
            from pysweb.workflow_protocol import evaluate_product
            evaluation = dict(config['evaluation'])
            evaluation.setdefault('scoring_start', plan['initialization']['analysis_start'])
            evaluate_product(output,evaluation,base/'evaluation',mask)
        grid_contract = assert_identical_grids(seb_final,output)
        atomic_json(base/'products/grid-contract.json',grid_contract)
        if 'point' in run:
            # A run at a point also delivers the daily series of its square as a table.
            from pysweb.point_series import write_point_series
            write_point_series(output, run['point'], products/'point_series.csv')
        if enabled:
            from pysweb.swb.transfer import evaluate_transfer
            tag = f'{start.replace("-","")}_{fit_end.replace("-","")}'
            score_start = max(pd.Timestamp(fit_start),pd.Timestamp(start)+pd.Timedelta(days=calibration.get('spinup_days',0)))
            evaluate_transfer(output,coarse/f'reference_ssm_daily_{tag}.nc',calibration_file,
                              str(score_start.date()),fit_end,base/'calibration-transfer.json',
                              surface_depth=calibration.get('surface_depth',50.))
    return plan
