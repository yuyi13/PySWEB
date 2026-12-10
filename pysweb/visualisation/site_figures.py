"""
Script: site_figures.py
Objective: Render concise, numerically checked figures for one accepted site trajectory.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-23
Last updated: 2026-12-10
Inputs: Exact evaluated series, pairs, native maps and five-layer heatmap input.
Outputs: PDF and 300-dpi PNG pages, inspection crops and automatic render receipts.
Usage: from pysweb.visualisation.site_figures import make_figures
Dependencies: matplotlib, numpy, pandas, Pillow, pysweb; optional Ghostscript.
"""
from pathlib import Path
import json
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.lines import Line2D
from PIL import Image
from pysweb.io.provenance import atomic_json
from pysweb.evaluation import metrics
from pysweb.visualisation import plot_heatmap

COLOURS = dict(default='#E18727',forcing='#0072B5',observed='#000000')
FS, TS, DPI = 10, 18, 300


def save_figure(fig, directory, name, checks):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width,height = fig.canvas.get_width_height()
    undrawn_ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            low,high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    undrawn_ticks.update((tick.label1,tick.label2))
    drawn_text = [item for item in fig.findobj(Text)
                  if item not in undrawn_ticks and item.get_visible() and item.get_text()]
    for item in drawn_text:
            b = item.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -1 or b.y0 < -1 or b.x1 > width+1 or b.y1 > height+1):
                raise ValueError(f'{name}: text outside canvas: {item.get_text()}')
    for footer in (item for item in drawn_text if item.get_gid()=='sweb-footer'):
        bounds = footer.get_window_extent(renderer)
        for item in drawn_text:
            if item is not footer and bounds.overlaps(item.get_window_extent(renderer)):
                raise ValueError(f'{name}: footer overlaps text: {item.get_text()}')
    fig.savefig(directory/f'{name}.png',dpi=DPI,facecolor='white')
    fig.savefig(directory/f'{name}.pdf',facecolor='white')
    raw = (directory/f'{name}.pdf').read_bytes()
    assert b'/Subtype /Type3' not in raw and b'/FontFile2 ' in raw
    if shutil.which('gs'):
        subprocess.run(['gs','-dSAFER','-dBATCH','-dNOPAUSE','-sDEVICE=nullpage',str(directory/f'{name}.pdf')],check=True,capture_output=True)
    inspect = directory/'inspection'
    inspect.mkdir(exist_ok=True)
    with Image.open(directory/f'{name}.png') as im:
        assert im.size == tuple(round(v*DPI) for v in fig.get_size_inches())
        thumb=im.copy()
        thumb.thumbnail((1500,1500))
        thumb.save(inspect/f'{name}_overview.png')
        w,h=im.size
        for tag,box in [('top',(0,0,w,min(h,700))),('bottom',(0,max(0,h-700),w,h))]:
            im.crop(box).save(inspect/f'{name}_{tag}.png')
    checks.append(dict(page=name,size_inches=fig.get_size_inches().tolist(),dpi=DPI,
                       canvas_bounds=True,embedded_font=True))
    plt.close(fig)


def time_axis(ax, run):
    ax.axvspan(pd.Timestamp(run['start']),pd.Timestamp(run['analysis_start']),color='#FFF3CF',zorder=0)
    ax.axvspan(pd.Timestamp(run['holdout_start']),pd.Timestamp(run['end']),color='#EAEAEA',zorder=0)
    ax.set_xlim(pd.Timestamp(run['start']),pd.Timestamp(run['end']))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(axis='y',color='.9',lw=.5)


def finite_limits(values, zero=True):
    a = np.concatenate([np.asarray(v,dtype=float).ravel() for v in values])
    a = a[np.isfinite(a)]
    if not len(a):
        return [0,1]
    low,high = float(a.min()),float(a.max())
    if zero:
        low = min(0,low)
    pad = max((high-low)*.05,.001)
    return [low-pad,high+pad]


def daily_layer(operator):
    """Find a daily panel with the same support as an evaluated soil operator."""
    if operator['units'] != 'm3 m-3':
        return None
    if operator['layer'] in (1,2,3):
        return operator['layer']
    # Interval operators retain layer=None in evaluation. An exact layer interval
    # has identical support; broader and partial intervals remain in scatters.
    for layer,interval in enumerate(([0.,50.],[50.,150.],[150.,300.]),1):
        if operator['interval_mm'] == interval:
            return layer
    return None


def heatmap_page(data, out, run, label, frame, hydraulic, font, checks):
    """Render the repository water-balance heatmap for the fixed station pixel.

    The heatmap module owns the page design. This page supplies the scoring
    phases, applies the site font sizes and verifies the plotted layer values.
    """
    inspect = out/'inspection'
    inspect.mkdir(parents=True,exist_ok=True)
    following = str((pd.Timestamp(run['end'])+pd.Timedelta(days=1)).date())
    phases = [[run['start'],run['analysis_start'],'Initialisation'],
              [run['analysis_start'],run['holdout_start'],'Development'],
              [run['holdout_start'],following,'Evaluation']]
    annotations = inspect/'heatmap_annotations.json'
    atomic_json(annotations,dict(phases=[p for p in phases if pd.Timestamp(p[0]) < pd.Timestamp(p[1])]))
    captured=[]
    original_close=plt.close
    try:
        plt.close=lambda f:captured.append(f)
        plot_heatmap.main(['--sweb-path',str(data/'heatmap_input.nc'),'--domain-mean','--start-date',run['start'],
            '--end-date',run['end'],'--cmap','esa_soil','--vmin','0','--vmax',str(max(.5,max(hydraulic['porosity']))),
            '--figsize','14','7','--annotations',str(annotations),'--output',str(inspect/'heatmap_upstream.png'),
            '--csv-out',str(out/'heatmap_exact_data.csv'),'--title',label+' · five-layer trajectory'])
    finally:
        plt.close=original_close
    fig=captured[-1]
    for item in fig.findobj(Text):
        # The page title and panel names use the title size; all other text is ordinary.
        item.set_fontsize(TS if item.get_fontsize() > FS+4 else FS)
        item.set_fontfamily(font)
        if item.get_gid()=='sweb-footer':
            item.set_text(item.get_text()+' · fixed station pixel · grey = missing')
    for ax in fig.axes:
        # Unicode superscripts keep the units in the page font.
        if 'Soil moisture' in ax.get_ylabel():
            ax.set_ylabel('Soil moisture (m³ m⁻³)')
        elif ax.get_ylabel().startswith('Flux'):
            ax.set_ylabel('Flux (mm day⁻¹)')
    plotted=pd.read_csv(out/'heatmap_exact_data.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    for layer in range(1,6):np.testing.assert_allclose(plotted[f'sweb_rzsm_layer_{layer}'],frame[f'start_layer_{layer}'].where(frame.continuous_trajectory_valid),atol=1e-14,rtol=0,equal_nan=True)
    save_figure(fig,out,'heatmap',checks)


def make_figures(plan):
    base = Path(plan['base'])
    data,out = base/'evaluation',base/'figures'
    out.mkdir(parents=True,exist_ok=True)
    available = {f.name for f in font_manager.fontManager.ttflist}
    required = {ord(c) for c in '³⁻¹–·'}
    font = next(n for n in ('Arial','DejaVu Sans') if n in available and required <= set(font_manager.get_font(font_manager.findfont(n)).get_charmap()))
    plt.rcParams.update({'font.family':font,'font.size':FS,'axes.labelsize':FS,'axes.titlesize':TS,
        'xtick.labelsize':FS,'ytick.labelsize':FS,'legend.fontsize':FS,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':None})
    frame = pd.read_csv(data/'point_series.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    pairs = pd.read_csv(data/'observation_pairs.csv.gz',parse_dates=['date'],float_precision='round_trip')
    evaluation = json.loads((data/'observation_evaluation.json').read_text())
    operators = evaluation['operators']
    point = json.loads((data/'point_operator.json').read_text())
    hydraulic = json.loads((data/'hydraulics.json').read_text())
    run = plan['config_values']['run']
    label = plan.get('label',run['name'])
    checks,statistics = [],[]
    storage_ops = [op for op in operators if op['units']=='mm']
    rows = 5 if storage_ops else 4
    fig,axes = plt.subplots(rows,1,figsize=(14,15 if storage_ops else 12),sharex=True)
    # Keep the same physical clearance for the footer on four- and five-panel pages.
    fig.subplots_adjust(left=.09,right=.98,bottom=1.425/fig.get_figheight(),top=.88,hspace=.50)
    fig.text(.09,.975,label+' · uncalibrated',fontsize=TS,va='top')
    handles = [Line2D([],[],color=COLOURS[k],lw=2,label=v) for k,v in [('default','SWEB'),('forcing','SSEBop ET forcing')]]
    handles.append(Line2D([],[],color='black',ls='none',marker='o',ms=5,label='Matched primary-QC observations'))
    fig.legend(handles=handles,ncol=3,loc='upper left',bbox_to_anchor=(.085,.945),frameon=False)
    # A point observation can exceed the model pixel's porosity. Preserve every
    # matched sample in the daily view and keep one scale across the three layers.
    daily_layers = {op['operator_id']:daily_layer(op) for op in operators}
    soil_operators = [key for key,layer in daily_layers.items() if layer is not None]
    soil_observed = pairs.loc[pairs.operator_id.isin(soil_operators)&pairs.qc.eq('clean'),'observed'].to_numpy(dtype=float)
    soil_observed = soil_observed[np.isfinite(soil_observed)]
    soil_limits = [0.,max(hydraulic['porosity'][:3])+.02]
    if soil_observed.size:
        soil_limits = [min(0.,float(soil_observed.min())-.02) if soil_observed.min()<0 else 0.,
                       max(soil_limits[1],float(soil_observed.max())+.02)]
    for layer,ax in enumerate(axes[:3],1):
        ax.plot(frame.index,frame[f'aligned_layer_{layer}'].where(frame.paired_valid),color=COLOURS['default'],lw=.65)
        for op in operators:
            if daily_layers[op['operator_id']]==layer:
                selected = pairs.loc[pairs.operator_id.eq(op['operator_id'])&pairs.qc.eq('clean')]
                ax.scatter(selected.date,selected.observed,s=2,c='black',rasterized=True)
        ax.set_ylim(*soil_limits)
        ax.set_ylabel('Soil moisture (m³ m⁻³)')
        ax.set_title(f'({chr(96+layer)}) Layer {layer} · '+['0–5 cm','5–15 cm','15–30 cm'][layer-1],loc='left',pad=10)
        time_axis(ax,run)
    ax=axes[3]
    for col,key in [('actual_et_aligned','default'),('et_forcing_aligned','forcing')]:
        ax.plot(frame.index,frame[col].where(frame.paired_valid),color=COLOURS[key],lw=.65)
    for op in operators:
        if op['interval_mm'] is None:
            selected=pairs.loc[pairs.operator_id.eq(op['operator_id'])&pairs.qc.eq('clean')]
            ax.scatter(selected.date,selected.observed,s=2,c='black',rasterized=True)
    ax.set_ylabel('ET (mm day⁻¹)')
    ax.set_title('(d) ET · forcing and realised flux',loc='left',pad=10)
    time_axis(ax,run)
    if storage_ops:
        ax=axes[4]
        series=pd.read_csv(data/'additional_storage_series.csv',index_col=0,parse_dates=True,float_precision='round_trip').iloc[:,0]
        ax.plot(series.index,series,color=COLOURS['default'],lw=.65)
        for op in storage_ops:
            selected=pairs.loc[pairs.operator_id.eq(op['operator_id'])&pairs.qc.eq('clean')]
            ax.scatter(selected.date,selected.observed,s=2,c='black',rasterized=True)
        ax.set_ylabel('Profile storage (mm)')
        ax.set_title('(e) Cheverelis · 0–90 cm storage · UTC',loc='left',pad=10)
        time_axis(ax,run)
    axes[-1].set_xlabel('Year · gold: initialisation; grey: evaluation')
    basis = 'UTC' if plan['observation_operator']['source']=='ISMN' else f"Local standard time (UTC{plan['observation_operator']['utc_offset_hours']:+g})"
    note='Centre diagnostics only; station outside accepted support.' if point['diagnostic_only'] else 'Fixed station pixel; depth and temporal approximations are recorded in evaluation.'
    basis_note=basis+' daily means/totals.'+(' Cheverelis storage uses UTC.' if storage_ops else '')
    fig.text(.09,.027,basis_note+'\n'+note+'\nOnly supported matched observations are overlaid; gaps remain missing.',fontsize=FS,gid='sweb-footer')
    save_figure(fig,out,'daily',checks)
    supported = [op for op in operators if (pairs.operator_id.eq(op['operator_id'])&pairs.qc.eq('clean')).any()]
    for page,begin in enumerate(range(0,len(supported),2),1):
        selected_ops=supported[begin:begin+2]
        fig,axes=plt.subplots(len(selected_ops),2,figsize=(12,6 if len(selected_ops)==1 else 11),squeeze=False)
        fig.subplots_adjust(left=.09,right=.97,bottom=.22 if len(selected_ops)==1 else .12,
                            top=.82 if len(selected_ops)==1 else .85,wspace=.34,hspace=.48)
        fig.text(.09,.96,label+' · matched observations',fontsize=TS,va='top')
        for row,op in enumerate(selected_ops):
            selected=pairs.loc[pairs.operator_id.eq(op['operator_id'])&pairs.qc.eq('clean')]
            model_columns=['default']+(['SSEBop_ET_forcing'] if op['interval_mm'] is None else [])
            limits=finite_limits([selected[['observed',*model_columns]]])
            for col,phase in enumerate(('development','evaluation')):
                ax=axes[row,col]
                sample=selected.loc[selected.phase.eq(phase)]
                ax.plot(limits,limits,color='.5',lw=.8)
                notes=[]
                for variable,colour,marker in [('default',COLOURS['default'],'o'),('SSEBop_ET_forcing',COLOURS['forcing'],'s')]:
                    if variable not in model_columns:
                        continue
                    ax.scatter(sample.observed,sample[variable],s=8,c=colour,marker=marker,alpha=.6,rasterized=True)
                    result=metrics(sample[variable],sample.observed)
                    statistics.append(dict(operator_id=op['operator_id'],qc='clean',phase=phase,model=variable,**result))
                    r='NA' if result['pearson_r'] is None else f"{result['pearson_r']:.2f}"
                    notes.append(('SWEB' if variable=='default' else 'Forcing')+f": R = {r} (N = {result['n']})")
                ax.text(.03,.97,'\n'.join(notes),transform=ax.transAxes,va='top',fontsize=FS,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
                ax.set_xlim(limits);ax.set_ylim(limits);ax.set_aspect('equal',adjustable='box')
                unit='mm day⁻¹' if op['interval_mm'] is None else ('mm' if op['units']=='mm' else 'm³ m⁻³')
                ax.set_xlabel(f'Observed ({unit})');ax.set_ylabel(f'Model ({unit})')
                interval='ET' if op['interval_mm'] is None else f"{'Storage' if op['units']=='mm' else 'SM'} {op['interval_mm'][0]/10:g}–{op['interval_mm'][1]/10:g} cm"
                ax.set_title(f'{op["operator_id"]} · {interval}\n{phase.capitalize()}',fontsize=FS,pad=8)
        fig.text(.09,.025,'Primary QC · each sensor/deployment has its own exact pairs. Strict-QC metrics and pairs are retained in evaluation.\nOrange: SWEB; blue: ET forcing. Unknown correlation is shown as NA.',fontsize=FS,gid='sweb-footer')
        save_figure(fig,out,f'scatter_{page:02d}',checks)
    maps=dict(np.load(data/f'maps_{plan.get("map_year",2025)}.npz'))
    meta=json.loads((data/'map_metadata.json').read_text())
    depth=meta.get('storage_depth_mm',[30,750])
    for name,variables,titles,unit,cmap in [
        ('storage_maps',['storage'],[f'Storage · {depth[0]/10:g}–{depth[1]/10:g} cm'],'Storage (mm)','YlGnBu'),
        ('et_maps',['et_forcing','actual_et'],['SSEBop ET forcing','Realised SWEB ET'],'ET (mm day⁻¹)','YlGnBu')]:
        limits=finite_limits([maps[v] for v in variables])
        limits[0]=max(0,limits[0])
        fig,axes=plt.subplots(len(variables),4,figsize=(12,6 if len(variables)==1 else 9.3),squeeze=False)
        fig.subplots_adjust(left=.08,right=.98,bottom=.32 if len(variables)==1 else .24,
                            top=.81,wspace=.15,hspace=.55)
        fig.text(.08,.975,label+f' · {meta["year"]}',fontsize=TS,va='top')
        for row,(variable,title) in enumerate(zip(variables,titles)):
            for col,month in enumerate(('January','April','July','October')):
                ax=axes[row,col]
                colour=plt.get_cmap(cmap).copy();colour.set_bad('#E5E5E5')
                im=ax.imshow(maps[variable][col],origin='upper',extent=meta['extent_km'],vmin=limits[0],vmax=limits[1],cmap=colour)
                if meta['extent_km'][0] <= 0 <= meta['extent_km'][1] and meta['extent_km'][2] <= 0 <= meta['extent_km'][3]:
                    ax.plot(0,0,marker='+',color='black',ms=9,mew=3)
                    ax.plot(0,0,marker='+',color='white',ms=8,mew=1.5)
                ax.set_title(month,fontsize=FS,pad=6)
                xmin,xmax,ymin,ymax=meta['extent_km']
                ax.set_xticks(np.arange(np.ceil(xmin/2)*2,xmax+1e-9,2))
                ax.set_yticks(np.arange(np.ceil(ymin/2)*2,ymax+1e-9,2))
                if col:ax.set_yticklabels([])
                else:ax.set_ylabel('North offset (km)')
                if row==len(variables)-1:ax.set_xlabel('East offset (km)')
                else:ax.set_xticklabels([])
            pos=axes[row,0].get_position()
            fig.text(pos.x0,pos.y1+.065,title,fontsize=TS)
        cax=fig.add_axes([.22,.18 if len(variables)==1 else .13,.58,.025])
        fig.colorbar(im,cax=cax,orientation='horizontal',label='Monthly mean '+unit)
        scale_note='All months share one storage scale.' if name=='storage_maps' else 'Forcing and realised ET share one scale.'
        fig.text(.5,.025,'Native 30 m grid · complete-month history support · grey = missing · + = fixed station\nCoordinates are offsets from the true station location. '+scale_note,ha='center',fontsize=FS,gid='sweb-footer')
        save_figure(fig,out,name,checks)
    heatmap_page(data,out,run,label,frame,hydraulic,font,checks)
    atomic_json(out/'figure_contract.json',dict(font=font,ordinary_font_pt=FS,title_font_pt=TS,dpi=DPI,colours=COLOURS,
        pages=checks,missing='NaNs preserved; unavailable observation panels omitted with evaluation coverage records',
        point_operator=point,daily_soil_limits=soil_limits,
        daily_soil_observation_count=int(soil_observed.size),
        daily_soil_operator_layers=daily_layers,
        visual_review='pending; automatic rendering is not visual acceptance'))
    atomic_json(out/'scatter_statistics.json',statistics)
    atomic_json(out/'figure_validation.json',dict(passed=True,pages=len(checks),heatmap_exact_data=True,visual_review_passed=False))
