"""
Script: site_rebuild.py
Objective: Rebuild the daily forcing of a delivered site package from its stored scene fields under the reconstruction rule of a new plan, so that the model stages run again without a new retrieval; the new plan may also name another precipitation input, other model options, a reference record of the aridity rule and a later first day of the run.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-18
Last updated: 2026-12-28
Inputs: A site plan with rebuild_from_package (package folder, the SHA-256 of its output manifest and, where the source container lies elsewhere, source_container); the package's retrieval product, provenance records and source container; the meteorology and template files of the configuration.
Outputs: In the working folder: the source container unpacked, acquisition_inputs.json, a retrieval product on the chip grid (ssebop/et_daily_ssebop_START_END.nc) with its scene records, and forcing-rebuild.json.
Usage: pysweb site --plan site.json --stages all  (the plan names rebuild_from_package)
Dependencies: numpy, pandas, xarray, rioxarray, netCDF4, pysweb.
"""
from pathlib import Path
import copy
import json
import os
import shutil
import tarfile

import numpy as np
import pandas as pd
import xarray as xr

from pysweb.io.provenance import atomic_json, sha256

# Daily fields that the reconstruction decides; every other variable of the product is a scene field,
# a meteorological field or a static field and is copied as stored.
DAILY_VALUES = ('etf_interp', 'ndvi_interp', 'ET', 'E_t', 'E_s', 'f_t')
DAILY_FLAGS = ('scene_supported', 'original_supported', 'spatial_fill_needed', 'boundary_extrapolated',
               'acquisition_gap_extended', 'low_demand_gap_extended', 'reconstructed')
# Records of the scene retrieval, which the rebuild does not repeat.
SCENE_RECORDS = ('selected-scenes.json', 'thermal-screen.json', 'gapfill-prepared.json')
RETRIEVAL_RECORDS = ('padding_acceptance.json', 'scene-calendar.json')
IDENTITY_TOLERANCE = 1e-6
# The reconstruction writes this attribute only for a partition other than the default, so a rebuilt product
# takes it from its new fields and never from its source.
RULE_ATTRIBUTES = ('reconstruction_partition',)


def _source(plan):
    source = plan['rebuild_from_package']
    package = Path(source['package'])
    manifest_path = package/'provenance/output_manifest.json'
    if sha256(manifest_path) != source['output_manifest_sha256']:
        raise ValueError('The source package is not the one the plan names')
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get('passed'):
        raise ValueError('The source package manifest is not marked as passed')
    return package, manifest


def _verified(package, manifest, name, folder=None):
    """A file of the package that equals its manifest entry; folder names another place that holds it."""
    path = Path(folder)/Path(name).name if folder else package/name
    entry = manifest['files'].get(name)
    if entry is None or not path.is_file() or sha256(path) != entry['sha256']:
        raise ValueError(f'Source package file missing or changed: {name}')
    return path


def _comparable(cfg):
    """Scientific configuration without paths and without what a rebuild may change.

    A rebuild may change the reconstruction partition, the precipitation input (its file is among the
    meteorology paths) and the model options that act after the retrieval: the base of the extraction
    threshold, a site calibration record, and the dry bound where the plan names a reference record of the
    aridity rule (acquire). It may also start later than its package (run_calendars bounds the first day).
    The scene retrieval and the reference demand stay as stored.
    """
    cfg = copy.deepcopy(cfg)
    for key in ('root', 'name', 'workers', 'gee_project', 'start'):
        cfg['run'].pop(key, None)
    retrieval = cfg['forcing']['retrieval']
    for key in ('landcover_file', 'dem_file', 'template_file', 'scene_cache_dir',
                'meteorology_raw_dir', 'meteorology_stack_dir', 'meteorology_files'):
        retrieval.pop(key, None)
    for section in ('soil', 'model'):
        cfg[section].pop('reference_file', None)
    cfg['landsat'].pop('manifest_file', None)
    if cfg['landsat'].get('cross_sensor') == 'none':
        del cfg['landsat']['cross_sensor']
    cfg['forcing']['reconstruction'].pop('partition', None)
    cfg['forcing'].pop('precipitation', None)
    for key in ('extraction_threshold', 'site_calibration_file'):
        cfg['model'].pop(key, None)
    return cfg


def run_calendars(old_cfg, cfg):
    """Days of the package and days of the rebuilt run.

    The rebuilt run may start later than its package, for example where a precipitation product begins
    after the first day of the package. It ends on the same day, and it starts no later than the first
    day of the analysis, so that the evaluated period keeps its warm-up. The daily forcing is still
    reconstructed on the calendar of the package and then cut, so every kept day holds the value that
    the full scene record gives it.
    """
    package_days = pd.date_range(old_cfg['run']['start'], old_cfg['run']['end'])
    days = pd.date_range(cfg['run']['start'], cfg['run']['end'])
    if not len(days) or days[-1] != package_days[-1]:
        raise ValueError('A rebuild ends on the last day of its package')
    if days[0] < package_days[0]:
        raise ValueError('A rebuild cannot start before its package')
    if days[0] > pd.Timestamp(cfg['run']['analysis_start']):
        raise ValueError('A rebuild cannot start after the first day of its analysis')
    return package_days, days


def _package_records(package, manifest):
    old_plan = json.loads(_verified(package, manifest, 'provenance/site_plan.json').read_text())
    old_cfg = json.loads(_verified(package, manifest, 'provenance/resolved_config.json').read_text())
    return old_plan, old_cfg


def rule_record(path, site_key):
    """What a plan names as its reference, if that is a record of the aridity rule for this site.

    A record of the aridity rule holds one dry factor from the climate of the site and names no cells of
    GSSM1km. It acts after the retrieval, as the other model options of a rebuild do, so it may take the
    place of the reference of the package. Any other file gives None.
    """
    from pysweb.swb.references import aridity_record
    # A changed record of the rule is refused here, with the reason.
    record = aridity_record(path)
    if record is None:
        return None
    if record['site'] != site_key:
        raise ValueError(f"The record of the aridity rule was written for another site: {record['site']}")
    return dict(schema_version=record['schema_version'], artifact_id=record['artifact_id'], sha256=sha256(path),
                aridity_index=record['aridity']['index'], dry_reference_factor=record['dry_reference_factor'])


def validate(plan):
    """A rebuild reuses the sources and the scene retrieval of its package, and its physical reference unless
    the plan names a record of the aridity rule."""
    for key in ('derive_physical_reference', 'acquire_missing_sources', 'reuse_pilot'):
        if plan.get(key):
            raise ValueError(f'A rebuild from a package cannot be combined with {key}')
    if plan.get('reference_coverage_policy') is not None:
        raise ValueError('A rebuild from a package reuses the physical reference of the package')
    # The package is only read. A destination or working folder inside it would replace its products.
    package = Path(plan['rebuild_from_package']['package']).resolve()
    for key in ('destination', 'base'):
        if plan.get(key):
            folder = Path(plan[key]).resolve()
            if folder == package or package in folder.parents:
                raise ValueError(f'A rebuild cannot write into the package it reads: {key}')


def acquire(plan):
    """Verify the package against its manifest and the plan, then unpack its source container."""
    validate(plan)
    cfg, base = plan['config_values'], Path(plan['base'])
    package, manifest = _source(plan)
    old_plan, old_cfg = _package_records(package, manifest)
    if _comparable(old_cfg) != _comparable(cfg):
        raise ValueError('The plan differs from the package in more than the reconstruction partition, '
                         'the precipitation input and the model options of a rebuild')
    run_calendars(old_cfg, cfg)
    for key in ('site_key', 'development_end', 'scientific_baseline'):
        if old_plan.get(key) != plan.get(key):
            raise ValueError(f'The plan differs from the package: {key}')
    if sha256(cfg['landsat']['manifest_file']) != manifest['files']['provenance/scenes.json']['sha256']:
        raise ValueError('The scene catalogue differs from the one of the package')
    # The physical reference depends on the forcing through the support mask only, and a continuous
    # reconstruction fills at least the days that a split one fills, so the artefact of the package stays valid.
    reference = json.loads(_verified(package, manifest, 'provenance/reference-validation.json').read_text())
    replaced_reference = None
    if sha256(cfg['model']['reference_file']) != reference['sha256']:
        # Another reference than that of the package is admitted for a record of the aridity rule alone.
        replaced_reference = rule_record(cfg['model']['reference_file'], plan.get('site_key'))
        if replaced_reference is None:
            raise ValueError('The physical reference differs from the one of the package')
        replaced_reference['package_reference_sha256'] = reference['sha256']
    product = _verified(package, manifest, 'products/SSEBop_ET.nc')
    # A package that was set aside for its replacement leaves its inputs in place; the plan then names
    # the folder that holds the source container.
    held = plan['rebuild_from_package'].get('source_container')
    container = _verified(package, manifest, 'inputs/sources.tar', held)
    members = json.loads(_verified(package, manifest, 'inputs/sources.manifest.json', held).read_text())
    if not members.get('passed') or sha256(container) != members['archive_sha256']:
        raise ValueError('The source container of the package changed')
    unpacked = []
    with tarfile.open(container) as archive:
        if set(archive.getnames()) != set(members['files']):
            raise ValueError('Source container membership differs from its manifest')
        for member in archive:
            target = (base/member.name).resolve()
            if not member.isfile() or base.resolve() not in target.parents:
                raise ValueError(f'Refused source container member: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.partial')
            with archive.extractfile(member) as stream, temporary.open('wb') as handle:
                shutil.copyfileobj(stream, handle, 8*1024**2)
            if sha256(temporary) != members['files'][member.name]['sha256']:
                raise ValueError(f'Source container payload differs: {member.name}')
            temporary.replace(target)
            unpacked.append(target)
    from pysweb.site_workflow import external_inputs, file_records
    atomic_json(base/'acquisition_inputs.json', dict(passed=True, rebuilt_from=str(package),
        output_manifest_sha256=plan['rebuild_from_package']['output_manifest_sha256'],
        source_implementation_commit=old_plan.get('implementation_commit'), source_run_id=old_plan.get('run_id'),
        retained_inputs=file_records(external_inputs(plan)), source_product=dict(path=str(product),
            sha256=manifest['files']['products/SSEBop_ET.nc']['sha256']),
        source_container_files=len(unpacked), scenes_downloaded=False, replaced_reference=replaced_reference))
    return [base/'acquisition_inputs.json', *unpacked]


def footprint_demand(plan, derived_reference, dates):
    """Reference demand on the footprint of the original retrieval, as that retrieval aligned it."""
    from rasterio.warp import transform_bounds
    from pysweb.io.grids import open_template, subset_template, spatial, align_to_grid
    cfg = plan['config_values']
    retrieval = cfg['forcing']['retrieval']
    extent = cfg['run']['extent']
    if derived_reference:
        # The original retrieval covered the reference cells of the extent.
        grid = subset_template(open_template(cfg['soil']['reference_file'], 'reference_ssm'), extent)
        extent = list(transform_bounds(grid.rio.crs, 'EPSG:4326', *grid.rio.bounds(), densify_pts=21))
    template = subset_template(open_template(retrieval['template_file']), extent)
    with xr.open_dataset(retrieval['meteorology_files']['et_tall_crop'], decode_coords='all') as ds:
        field = spatial(ds['et_tall_crop']).load()
    return align_to_grid(field.sel(time=dates), template).astype('float32')


def footprint_candidates(package, manifest, old_plan):
    """Whether the retrieval of the package covered the reference cells of its extent.

    A plan that derived its physical reference retrieved over those cells, and the footprint mean of the
    demand, which the gap rule reads, depends on it. A package that is itself a rebuild holds the fact in
    its rebuild record. A rebuild made before the record held it leaves both footprints open; the stored
    reference demand, which must be reproduced exactly, then decides.
    """
    if 'provenance/forcing-rebuild.json' in manifest['files']:
        earlier = json.loads(_verified(package, manifest, 'provenance/forcing-rebuild.json').read_text())
        if 'reference_cell_footprint' in earlier:
            return [bool(earlier['reference_cell_footprint'])]
        return [True, False]
    return [bool(old_plan.get('derive_physical_reference'))]


def daily_fields(product, dates, *, reconstruction, development_end, demand=None, workers=1):
    """Daily forcing from the scene fields of a retrieval product, computed as the retrieval computes it."""
    from pysweb.forcing import reconstruct
    from pysweb.ssebop.core import et_from_fraction
    with xr.open_dataset(product, decode_coords='all') as ds:
        scenes = xr.Dataset(dict(etf=ds.etf_observed, ndvi=ds.ndvi_observed,
                                 original_support=ds.original_support)).rename(scene_time='time').load()
        reference = ds.reference_et.load()
    if not pd.DatetimeIndex(reference.time.values).equals(pd.DatetimeIndex(dates)):
        raise ValueError('The product calendar differs from the run calendar')
    gap_demand = {}
    if reconstruction.get('low_demand_gap') is not None:
        gap_demand = dict(demand=demand)
    daily = reconstruct(scenes, dates, development_end=development_end, workers=workers,
                        **reconstruction, **gap_demand)
    et = et_from_fraction(daily.etf, reference, fraction_type='alfalfa', reference_type='alfalfa')
    ft = (1.26*daily.ndvi-.18).clip(0, 1)
    result = daily.rename(etf='etf_interp', ndvi='ndvi_interp')
    result['ET'], result['E_t'], result['E_s'], result['f_t'] = et, et*ft, et*(1-ft), ft
    return result


def _stored(variable, values):
    """Values in the stored type of a product variable; missing values take its fill value."""
    for key in ('scale_factor', 'add_offset'):
        if key in variable.ncattrs() and float(variable.getncattr(key)) != (1.0 if key == 'scale_factor' else 0.0):
            raise ValueError(f'Packed product variable: {variable.name}')
    values = np.asarray(values)
    if variable.dtype.kind == 'f':
        raw = values.astype(variable.dtype)
        if '_FillValue' in variable.ncattrs() and not np.isnan(variable.getncattr('_FillValue')):
            raw[np.isnan(raw)] = variable.getncattr('_FillValue')
        return raw
    if not np.isfinite(values).all():
        raise ValueError(f'Missing value in the flag {variable.name}')
    return values.astype(variable.dtype)


def _decoded(variable, raw):
    """Stored values as float64 with NaN where the variable holds its fill value."""
    values = np.asarray(raw).astype('float64')
    if '_FillValue' in variable.ncattrs():
        fill = variable.getncattr('_FillValue')
        if not np.isnan(fill):
            values[np.asarray(raw) == fill] = np.nan
    return values


def _step(variable):
    """Block length along the first dimension that follows the chunks of the variable."""
    chunks = variable.chunking() if variable.ndim else None
    first = chunks[0] if chunks not in (None, 'contiguous') else 32
    return first*max(1, 32//first)


def _daily_names(source, fields):
    """Daily fields of the product; the rebuilt fields must be the same set."""
    stored = [name for name in (*DAILY_VALUES, *DAILY_FLAGS) if name in source.variables]
    if set(stored) != {name for name in fields.data_vars}:
        raise ValueError('The rebuilt daily fields differ in name from the ones of the product')
    for name in stored:
        if source.variables[name].dimensions[0] != 'time':
            raise ValueError(f'Unexpected dimension order: {name}')
    return stored


def compare_with_stored(product, fields):
    """Largest difference between rebuilt daily fields and the ones stored in the product."""
    import netCDF4 as nc
    record = {}
    with nc.Dataset(product) as source:
        for name in _daily_names(source, fields):
            variable = source.variables[name]
            variable.set_auto_maskandscale(False)
            values = fields[name].transpose(*variable.dimensions)
            step = _step(variable)
            differing, largest = 0, 0.0
            for begin in range(0, variable.shape[0], step):
                part = slice(begin, begin+step)
                old = _decoded(variable, variable[part])
                new = _decoded(variable, _stored(variable, values.isel(time=part).values))
                presence = np.isfinite(old) != np.isfinite(new)
                both = np.isfinite(old) & np.isfinite(new)
                delta = np.abs(old[both]-new[both])
                differing += int(presence.sum())+int((delta > 0).sum())
                if presence.any():
                    largest = float('inf')
                elif delta.size:
                    largest = max(largest, float(delta.max()))
            record[name] = dict(differing_values=differing, largest_difference=largest)
    return record


def write_product(product, output, fields, attributes, first_day=0):
    """Copy a retrieval product with new daily fields; all other variables keep their stored values.

    first_day is the number of leading days of the product that the output leaves out: every variable
    along time then begins on that day, and fields holds the kept days only. Scene fields keep every scene.
    """
    import netCDF4 as nc
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'.{output.name}.{os.getpid()}.tmp')
    try:
        with nc.Dataset(product) as source, nc.Dataset(temporary, 'w') as target:
            daily = _daily_names(source, fields)
            target.setncatts({name: source.getncattr(name) for name in source.ncattrs() if name not in RULE_ATTRIBUTES})
            target.setncatts(attributes)
            if first_day and not 0 < first_day < len(source.dimensions['time']):
                raise ValueError('The first kept day lies outside the product calendar')
            for name, dimension in source.dimensions.items():
                target.createDimension(name, len(dimension)-(first_day if name == 'time' else 0))
            for name, variable in source.variables.items():
                fill = variable.getncattr('_FillValue') if '_FillValue' in variable.ncattrs() else None
                options = {'zlib': True, 'complevel': 3} if variable.ndim else {}
                chunks = variable.chunking() if variable.ndim else None
                if chunks not in (None, 'contiguous'):
                    options['chunksizes'] = chunks
                new = target.createVariable(name, variable.datatype, variable.dimensions, fill_value=fill, **options)
                new.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != '_FillValue'})
                variable.set_auto_maskandscale(False)
                new.set_auto_maskandscale(False)
                if not variable.ndim:
                    new[...] = variable[...]
                    continue
                values = fields[name].transpose(*variable.dimensions) if name in daily else None
                # Only the leading dimension may be time, so that a later first day is one offset of the blocks.
                if 'time' in variable.dimensions[1:]:
                    raise ValueError(f'Unexpected dimension order: {name}')
                skipped = first_day if variable.dimensions[0] == 'time' else 0
                if values is not None and values.sizes['time'] != new.shape[0]:
                    raise ValueError(f'The rebuilt field {name} does not hold the days of the output')
                step = _step(variable)
                for begin in range(0, new.shape[0], step):
                    part = slice(begin, begin+step)
                    stored = slice(skipped+begin, min(skipped+begin+step, variable.shape[0]))
                    new[part] = variable[stored] if values is None else _stored(variable, values.isel(time=part).values)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def describe_change(product, fields, development_end):
    """Where the rebuilt ET fraction leaves the stored one, and whether any stored day is lost.

    Pixels with a value on every day up to development_end form the support of the model run and of
    the physical reference, so their number before and after is recorded. NDVI follows its own fill,
    so stored NDVI values that the new fields no longer hold are counted beside those of the ET fraction.
    """
    with xr.open_dataset(product, decode_coords='all') as ds:
        old = ds.etf_interp.load()
        ndvi_lost = np.isfinite(ds.ndvi_interp.values) & ~np.isfinite(fields['ndvi_interp'].transpose(*ds.ndvi_interp.dims).values)
    new = fields['etf_interp'].transpose(*old.dims).values.astype(old.dtype)
    days = pd.DatetimeIndex(old.time.values)
    present_old, present_new = np.isfinite(old.values), np.isfinite(new)
    lost, gained = present_old & ~present_new, ~present_old & present_new
    delta = np.abs(new.astype('float64')-old.values.astype('float64'))
    changed = np.flatnonzero(np.nan_to_num(delta, nan=0.0).reshape(len(days), -1).max(axis=1) > IDENTITY_TOLERANCE)
    span = lambda flags: [str(days[index].date()) for index in np.flatnonzero(flags.reshape(len(days), -1).any(axis=1))[[0, -1]]] \
        if flags.any() else [None, None]
    development = days <= pd.Timestamp(development_end)
    complete = lambda present: present[development].all(axis=0)
    before, after = complete(present_old), complete(present_new)
    return dict(changed_days=int(len(changed)),
        first_changed_day=str(days[changed[0]].date()) if len(changed) else None,
        last_changed_day=str(days[changed[-1]].date()) if len(changed) else None,
        largest_change=float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.0,
        values_lost=int(lost.sum()), values_gained=int(gained.sum()), ndvi_values_lost=int(ndvi_lost.sum()),
        first_day_with_loss=span(lost)[0], last_day_with_loss=span(lost)[1],
        first_day_with_gain=span(gained)[0], last_day_with_gain=span(gained)[1],
        pixels_complete_in_development=[int(before.sum()), int(after.sum())],
        pixels_newly_complete_in_development=int((after & ~before).sum()))


def retrieve(plan):
    """Write the retrieval product of the plan from the scene fields of the package."""
    from pysweb.io.provenance import input_manifest, save_output_manifest
    validate(plan)
    cfg, base = plan['config_values'], Path(plan['base'])
    package, manifest = _source(plan)
    old_plan, old_cfg = _package_records(package, manifest)
    product = _verified(package, manifest, 'products/SSEBop_ET.nc')
    start, end = cfg['run']['start'], cfg['run']['end']
    # The reconstruction runs on the calendar of the package; a later first day of the plan cuts its result.
    dates, kept = run_calendars(old_cfg, cfg)
    first_day = int(len(dates)-len(kept))
    workers = min(2, cfg['run']['workers'], plan.get('scene_workers', 2))
    with xr.open_dataset(product, decode_coords='all') as ds:
        stored_demand = ds.reference_et.load()
    demand, refused = None, []
    for reference_cells in footprint_candidates(package, manifest, old_plan):
        try:
            candidate = footprint_demand(plan, reference_cells, dates)
            chip = candidate.sel(x=stored_demand.x, y=stored_demand.y).transpose(*stored_demand.dims)
        except (KeyError, ValueError) as error:
            # A footprint that cannot be built, or that does not hold every pixel of the chip, is another footprint.
            refused.append(f'{type(error).__name__}: {error}'[:200])
            continue
        if np.array_equal(chip.values, stored_demand.values, equal_nan=True):
            demand = candidate
            break
        refused.append('demand differs on the chip')
    if demand is None:
        raise ValueError(f'The reference demand of the plan differs from the one stored in the package ({"; ".join(refused)})')
    series = demand.mean([dim for dim in demand.dims if dim != 'time'], skipna=True).to_series()
    del demand, candidate, stored_demand
    # 1. Under the rule of the package, the scene fields must give back its stored daily fields.
    old_rule = old_cfg['forcing']['reconstruction']
    again = daily_fields(product, dates, reconstruction=old_rule, development_end=old_plan['development_end'],
                         demand=series, workers=workers)
    identity = compare_with_stored(product, again)
    worst = max(item['largest_difference'] for item in identity.values())
    record = dict(passed=False, package=str(package), source_rule=old_rule, rule=cfg['forcing']['reconstruction'],
        identity_tolerance=IDENTITY_TOLERANCE, identity=identity, reference_cell_footprint=bool(reference_cells),
        calendar=dict(package_start=str(dates[0].date()), start=str(kept[0].date()), end=str(kept[-1].date()),
                      leading_days_left_out=first_day, reconstructed_on='calendar of the package'))
    if worst > IDENTITY_TOLERANCE:
        atomic_json(base/'forcing-rebuild.json', record)
        raise ValueError('The scene fields of the package do not give back its daily fields')
    # The gap decisions of the package come back as well; they rest on the footprint mean of the demand.
    if 'provenance/low-demand-gaps.json' in manifest['files']:
        decided = json.loads(_verified(package, manifest, 'provenance/low-demand-gaps.json').read_text())
        if decided != json.loads(again.attrs.get('low_demand_gap_json', 'null')):
            atomic_json(base/'forcing-rebuild.json', record)
            raise ValueError('The gap decisions of the package are not reproduced')
    del again
    # 2. The daily fields under the rule of the plan.
    fields = daily_fields(product, dates, reconstruction=cfg['forcing']['reconstruction'],
                          development_end=plan['development_end'], demand=series, workers=workers)
    change = describe_change(product, fields, plan['development_end'])
    record.update(change=change)
    if change['values_lost'] or change['ndvi_values_lost']:
        # A gap that the split carried across the boundary can be refused once it is judged as one gap.
        atomic_json(base/'forcing-rebuild.json', record)
        raise ValueError(f"The rule of the plan leaves {change['values_lost']} stored values of the ET fraction "
                         f"({change['first_day_with_loss']} to {change['last_day_with_loss']}) and "
                         f"{change['ndvi_values_lost']} of NDVI without forcing")
    output = base/'ssebop'/f'et_daily_ssebop_{start}_{end}.nc'
    attributes = {key: value for key, value in fields.attrs.items()}
    if first_day:
        # The gap decisions in the attributes and in the gap record cover the calendar of the package.
        fields = fields.sel(time=kept)
        attributes['rebuild_calendar'] = (f'daily fields reconstructed from {dates[0].date()} and '
                                          f'kept from {kept[0].date()}')
    write_product(product, output, fields, attributes, first_day)
    gap_record = base/'ssebop/low-demand-gaps.json'
    if 'low_demand_gap_json' in fields.attrs:
        atomic_json(gap_record, json.loads(fields.attrs['low_demand_gap_json']))
    save_output_manifest(output, input_manifest(dict(reconstruction=cfg['forcing']['reconstruction'],
        development_end=plan['development_end'], rebuilt_from=plan['rebuild_from_package']), [product]))
    outputs = [output, Path(str(output)+'.manifest.json')]
    if 'low_demand_gap_json' in fields.attrs:
        outputs.append(gap_record)
    for names, folder in ((SCENE_RECORDS, base), (RETRIEVAL_RECORDS, base/'ssebop')):
        for name in names:
            if f'provenance/{name}' in manifest['files']:
                shutil.copyfile(_verified(package, manifest, f'provenance/{name}'), folder/name)
                outputs.append(folder/name)
    record.update(passed=True, scene_fields='copied as stored', daily_fields=[*DAILY_VALUES, *DAILY_FLAGS],
                  output=str(output), output_sha256=sha256(output))
    atomic_json(base/'forcing-rebuild.json', record)
    return outputs+[base/'forcing-rebuild.json']


def check_chip_window(plan):
    """The chip of the rebuilt run is the chip of the package."""
    package, manifest = _source(plan)
    old = json.loads(_verified(package, manifest, 'provenance/chip-window.json').read_text())
    new = json.loads((Path(plan['base'])/'chip-window.json').read_text())
    if old != new:
        raise ValueError('The chip window differs from the one of the package')
