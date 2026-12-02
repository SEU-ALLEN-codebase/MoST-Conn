"""Binned Spearman analysis preserving paths; run main() directly. Percentile 95% CIs use 1,000
region-pair cluster bootstrap resamples. Resample both directions of each unordered pair
together; shared-region dependence remains.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

VERSION = 2
BOOTSTRAPS = 1000
SEED = 20261022
COLORS = ['#246B9E', '#419379', '#D47732']
MODES = ('all', 'nonzero') if VERSION == 1 else ('all', 'nonzero', 'strong')
NAMES = {'all': 'All', 'nonzero': 'Connected', 'strong': 'Strongly connected'}

def rho(x, y):
    a, b = rankdata(x), rankdata(y)
    a, b = a-a.mean(), b-b.mean()
    den = np.sqrt(np.dot(a,a)*np.dot(b,b))
    return float(np.dot(a,b)/den) if den > 0 else np.nan

def interval(group, rng):
    if len(group) < 3 or group.connection.nunique() < 2 or group.gene.nunique() < 2:
        return np.nan, np.nan, np.nan, 0
    x, y = group.connection.to_numpy(), group.gene.to_numpy()
    estimate = rho(x,y)
    _, inv = np.unique(group.pair, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    sizes = np.bincount(inv)
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    # Each unordered pair has at most two directions; use two columns then remove missing second directions.
    units = np.full((len(sizes), 2), -1, dtype=int)
    units[:,0] = order[offsets]
    both = sizes == 2
    units[both,1] = order[offsets[both]+1]
    samples = []
    for _ in range(BOOTSTRAPS):
        ids = units[rng.integers(0,len(units),len(units))].ravel()
        ids = ids[ids >= 0]
        samples.append(rho(x[ids],y[ids]))
    samples = np.asarray(samples)
    samples = samples[np.isfinite(samples)]
    lo, hi = np.quantile(samples,[.025,.975]) if len(samples) >= .9*BOOTSTRAPS else (np.nan,np.nan)
    return estimate, lo, hi, len(samples)

def summarize(frames,key,edges,threshold,rng):
    n = len(frames['gene'])
    i,j = np.where(~np.eye(n,dtype=bool))
    data = pd.DataFrame({k:f.to_numpy()[i,j] for k,f in frames.items()})
    data['pair'] = np.minimum(i,j)*n + np.maximum(i,j)
    assert np.isfinite(data.to_numpy()).all()
    assert data[key].between(edges[0],edges[-1]).all()
    result = {}
    for mode in MODES:
        sub = data if mode == 'all' else data.loc[data.connection != 0 if mode == 'nonzero' else data.connection > threshold]
        ids = np.minimum(np.searchsorted(edges,sub[key],side='right')-1,len(edges)-2)
        rows=[]
        for b in range(len(edges)-1):
            g=sub.loc[ids==b]
            bin_seed = SEED + ('spatial','ontology','morphology').index(key)*100 + ('all','nonzero','strong').index(mode)*10 + b
            r,lo,hi,nb=interval(g,np.random.default_rng(bin_seed))
            rows.append(dict(lower=edges[b],upper=edges[b+1],midpoint=(edges[b]+edges[b+1])/2,
                n_directed_connections=len(g),n_unordered_pairs=g.pair.nunique(),n_zero=int((g.connection==0).sum()),
                grouping_sd=g[key].std(),spearman_rho=r,ci_lower=lo,ci_upper=hi,bootstrap_valid=nb,
                status='defined' if np.isfinite(r) else 'insufficient entries or constant variable'))
        result[mode]=pd.DataFrame(rows)
        assert result[mode].n_directed_connections.sum()==len(sub)
    return result

def fit_bins(t):
    v=t.loc[np.isfinite(t.spearman_rho)]
    if len(v)<2:
        return dict(n_valid_bins=len(v),slope=np.nan,intercept=np.nan,r_squared=np.nan,weighted_correlation=np.nan)
    x,y=v.midpoint.to_numpy(),v.spearman_rho.to_numpy()
    w=v.n_directed_connections.to_numpy(dtype=float)
    a,b=np.polyfit(x,y,1,w=np.sqrt(w))
    dx=x-np.average(x,weights=w)
    dy=y-np.average(y,weights=w)
    total=np.sum(w*dy**2)
    denominator=np.sqrt(np.sum(w*dx**2)*total)
    correlation=float(np.clip(np.sum(w*dx*dy)/denominator,-1,1)) if denominator>0 else np.nan
    return dict(n_valid_bins=len(v),slope=a,intercept=b,r_squared=1-np.sum(w*(y-a*x-b)**2)/total if total>0 else np.nan,weighted_correlation=correlation)

def lowess_matrix(x, grid, counts, fraction=.65):
    """Local linear smoother: tricube distance weights times directed bin counts."""
    counts=np.asarray(counts,dtype=float)
    counts=counts/counts.max()
    weights=[]
    for point in grid:
        distance=np.abs(x-point)
        bandwidth=np.sort(distance)[min(len(x)-1,max(2,int(np.ceil(fraction*len(x))))-1)]
        w=np.maximum(1-(distance/max(bandwidth,1e-12))**3,0)**3 * counts
        design=np.column_stack([np.ones(len(x)),x-point])
        weights.append((np.linalg.pinv(design.T@(w[:,None]*design))@ (design.T*w))[0])
    return np.asarray(weights)


def bubble(n):
    """Reduced marker area; retains logarithmic encoding of directed pair counts."""
    return 22*np.log10(np.maximum(np.asarray(n),1))


def smooth_series(ax,t,color,label,output,key):
    valid=np.isfinite(t.spearman_rho)
    v=t.loc[valid]
    ax.scatter(v.midpoint,v.spearman_rho,s=bubble(v.n_directed_connections),color=color,edgecolor='white',lw=.6,zorder=4)
    # Ontology: smooth across empty bins using only observed, valid bins.
    # Other dimensions retain separate contiguous runs.
    runs=np.split(np.flatnonzero(valid),np.flatnonzero(np.diff(np.flatnonzero(valid))>1)+1)
    if key == 'ontology':
        runs = [np.flatnonzero(valid)]
    exported=[]
    for run in runs:
        if len(run)==1:
            z=t.iloc[run]
            ax.vlines(z.midpoint,z.ci_lower,z.ci_upper,color=color,lw=1.4)
            continue
        z=t.iloc[run]
        xx=np.linspace(z.midpoint.min(),z.midpoint.max(),180)
        if len(run)==2:
            # Two bins cannot define curvature: show linear interpolation of their CIs.
            fraction=(xx-z.midpoint.iloc[0])/(z.midpoint.iloc[-1]-z.midpoint.iloc[0])
            operator=np.column_stack([1-fraction,fraction])
        else:
            operator=lowess_matrix(z.midpoint.to_numpy(),xx,z.n_directed_connections.to_numpy())
        yy=operator@z.spearman_rho.to_numpy()
        # Descriptive envelope of smoothed pointwise bin CI endpoints, not a fit CI.
        lo=operator@z.ci_lower.to_numpy(); hi=operator@z.ci_upper.to_numpy()
        ax.plot(xx,yy,color=color,lw=2.8,label=label)
        ax.fill_between(xx,np.minimum(lo,hi),np.maximum(lo,hi),color=color,alpha=.15,lw=0)
        exported.append(pd.DataFrame(dict(x=xx,rho=yy,envelope_lower=np.minimum(lo,hi),envelope_upper=np.maximum(lo,hi))))
    fitted=fit_bins(t)
    if np.isfinite(fitted['slope']):
        xx=np.array([v.midpoint.min(),v.midpoint.max()])
        ax.plot(xx,fitted['slope']*xx+fitted['intercept'],color=color,ls='--',lw=2,alpha=.9,zorder=3)
    if exported:
        pd.concat(exported).to_csv(output/f'{key}_{label.lower()}_smooth.csv',index=False)


def pair_data(frames):
    n=len(frames['gene']); i,j=np.where(~np.eye(n,dtype=bool))
    d=pd.DataFrame({k:f.to_numpy()[i,j] for k,f in frames.items()})
    d['pair']=np.minimum(i,j)*n+np.maximum(i,j)
    return d


def draw_overlay(results,raw,threshold,output):
    from scipy.stats import gaussian_kde
    fig=plt.figure(figsize=(24,10))
    grid=fig.add_gridspec(2,3,height_ratios=[1,4],hspace=.20,wspace=.25)
    density_rows=[]
    for col,(key,label,edges,tables) in enumerate(results):
        ax=fig.add_subplot(grid[1,col]); ridge=fig.add_subplot(grid[0,col],sharex=ax)
        for mode,color in zip(('all','nonzero'),COLORS):
            smooth_series(ax,tables[mode],color,NAMES[mode],output,key)
        ax.axhline(0,color='#939BA3',ls=':',lw=2.6)
        ax.set(xlim=(edges[0],edges[-1]),xlabel=label,ylabel='Spearman $\\rho$' if col==0 else '')
        ax.margins(y=.10)
        ax.autoscale_view(scalex=False,scaley=True)
        ymin,ymax=ax.get_ylim()
        ax.set_ylim(ymin-.35*(ymax-ymin),ymax)  # Reserve room for the larger counts.
        ax.spines[['top','right']].set_visible(False)
        ax.grid(False)
        ax.spines[['left','bottom']].set_linewidth(1.6)
        ax.tick_params(labelsize=23, width=1.6, pad=8)
        ax.xaxis.label.set_size(26)
        ax.yaxis.label.set_size(26)
        if key in ('spatial','ontology','morphology'):
            bottom,top=ax.get_ylim()
            ax.set_ylim(bottom,top+.35*(top-bottom))
        ax.text(.025,.965,'Weighted correlation coefficient',transform=ax.transAxes,va='top',fontsize=21)
        for mode,color,x in [('all',COLORS[0],.025),('nonzero',COLORS[1],.48)]:
            coefficient=fit_bins(tables[mode])['weighted_correlation']
            ax.text(x,.855,f'{NAMES[mode]}: {coefficient:.3f}',transform=ax.transAxes,va='top',fontsize=21,color=color)
        d=raw[key]; values=d.loc[d.connection>threshold,key].to_numpy()
        if len(values)>1 and np.std(values)>0:
            xx=np.linspace(edges[0],edges[-1],500)
            kde=gaussian_kde(values)
            # Reflection at the known domain boundaries, then restrict to the domain.
            yy=kde(xx)+kde(2*edges[0]-xx)+kde(2*edges[-1]-xx)
            ridge.fill_between(xx,yy,color=COLORS[2],alpha=.35)
            ridge.plot(xx,yy,color=COLORS[2],lw=1.8)
            ridge.plot(values,np.zeros(len(values)),'|',color=COLORS[2],alpha=.5,ms=5)
            density_rows.append(dict(dimension=key,n=len(values),minimum=values.min(),maximum=values.max(),fraction_above_055=np.mean(values>.55)))
        ridge.set_title(label,fontsize=26,pad=52)
        ridge.text(.02,1.03,f'Strongly connected: n = {len(values):,}',transform=ridge.transAxes,ha='left',fontsize=21,color='#954711')
        ridge.set_axis_off()
        ax.text(.97,.045,f'All: {len(d):,}\nConnected: {(d.connection!=0).sum():,}',transform=ax.transAxes,ha='right',va='bottom',fontsize=21,linespacing=1.45)
    handles=[Line2D([],[],color=c,lw=3,label=NAMES[m]) for m,c in zip(('all','nonzero','strong'),COLORS)]
    handles += [Line2D([],[],color='#555555',lw=2,ls='--',label='Linear fit weighted by n')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=4,frameon=False,fontsize=21)
    bubble_handles=[Line2D([],[],ls='none',marker='o',markersize=np.sqrt(bubble(n)),color='#777777',markeredgecolor='white',label=f'n = {n:,}') for n in [10,100,1000,10000]]
    fig.legend(handles=bubble_handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False,fontsize=19,title='Bin size (directed brain-region pairs)',title_fontsize=21)
    fig.subplots_adjust(top=.73,bottom=.23,left=.06,right=.985)
    fig.text(.5,.025,'Solid: LOWESS weighted by bin n (two-bin segments: linear); dashed: original n-weighted linear fit; shading: smoothed pointwise 95% pair-bootstrap CI envelope.\nTop: strongly connected KDE and observed values. Ontology LOWESS bridges empty bins; no observations are imputed.\nShading is descriptive, not a confidence band for the LOWESS fit.',ha='center',fontsize=15,linespacing=1.7)
    save_figure(fig,output,'spearman_overlay_ridges_1x3')
    pd.DataFrame(density_rows).to_csv(output/'strong_density_summary.csv',index=False)


def save_figure(fig,output,name):
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    fig.savefig(output/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(output/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(output/f'{name}_preview.png',dpi=110,bbox_inches='tight')
    plt.close(fig)


def add_landscape_colorbar(fig, limit=1, extend='neither'):
    """Shared colorbar styling with a configurable range."""
    scale = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-limit, limit), cmap='RdBu_r')
    cb = fig.colorbar(scale, cax=fig.add_axes([.88,.29,.025,.43]), extend=extend)
    cb.set_label('Local Spearman ρ', fontsize=52, labelpad=28)
    cb.set_ticks(np.linspace(-limit,limit,5))
    cb.ax.tick_params(labelsize=56, width=2, pad=18)
    cb.outline.set_linewidth(2.2)
    return cb


def draw_landscape(frames,output,xkey,ykey):
    """Local Spearman in fixed elliptical windows; rank anew within every window."""
    data=pair_data(frames)
    dimensions={'spatial': ('Spatial closeness',0,1,.10),
                'ontology': ('Ontological similarity',0,1,.10),
                'morphology': ('Morphological similarity',-1,1,.20)}
    xlabel,xmin,xmax,hx=dimensions[xkey]
    ylabel,ymin,ymax,hy=dimensions[ykey]
    gx=np.linspace(xmin,xmax,85); gy=np.linspace(ymin,ymax,85)
    suffix=f'{ykey}_vs_{xkey}'
    fig,axes=plt.subplots(2,1,figsize=(16,24),sharex=True,sharey=True)
    records=[]
    for ax,mode in zip(axes,('all','nonzero')):
        d=data if mode=='all' else data.loc[data.connection!=0]
        surface=np.full((len(gy),len(gx)),np.nan)
        for iy,y in enumerate(gy):
            for ix,x in enumerate(gx):
                distance=((d[xkey]-x)/hx)**2+((d[ykey]-y)/hy)**2
                g=d.loc[distance<=1]
                pairs=g.pair.nunique()
                r=rho(g.connection.to_numpy(),g.gene.to_numpy()) if pairs>=30 else np.nan
                surface[iy,ix]=r
                records.append(dict(mode=mode,**{xkey:x,ykey:y},n_directed=len(g),n_pairs=pairs,rho=r))
        masked=np.ma.masked_invalid(surface)
        im=ax.contourf(gx,gy,masked,levels=np.linspace(-1,1,41),cmap='RdBu_r',vmin=-1,vmax=1,corner_mask=False)
        finite=surface[np.isfinite(surface)]
        if len(finite) and finite.min()<0<finite.max():
            contours=ax.contour(gx,gy,masked,levels=[0],colors='white',linewidths=2.5,corner_mask=False)
            # The white zero contour is identified in the figure caption.
        ax.set(title=f'{NAMES[mode]} | {len(d):,} directed pairs',xlabel=xlabel,xlim=(xmin,xmax),ylim=(ymin,ymax),facecolor='#EEEEEE')
        ax.spines[['top','right']].set_visible(False)
        ax.set_box_aspect(1)
        ax.set_xticks(np.linspace(xmin,xmax,5))
        ax.set_yticks(np.linspace(ymin,ymax,5))
        ax.tick_params(pad=14)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, pos: '1.0' if np.isclose(value, 1) else f'{value:g}'))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, pos: '1.0' if np.isclose(value, 1) else f'{value:g}'))
        ax.set_title(ax.get_title(),pad=30)
        ax.tick_params(axis='both',labelsize=40,width=2)
        for spine in ax.spines.values():
            spine.set_linewidth(2.2)
    for ax in axes:
        ax.set_ylabel(ylabel,fontsize=42,labelpad=28)
        ax.set_xlabel(xlabel,fontsize=42,labelpad=28)
        ax.title.set_fontsize(40)
        ax.tick_params(labelbottom=True)
    fig.subplots_adjust(left=.14,right=.83,bottom=.14,top=.91,hspace=.55)
    add_landscape_colorbar(fig)
    fig.suptitle('2D connectivity–transcriptome coupling',fontsize=40,y=.98)
    fig.text(.48,.005,f'{len(frames["gene"])} matched regions; off-diagonal directed pairs. Local ellipse half-widths: {hx:.2f} {xkey} / {hy:.2f} {ykey}.\nAt least 30 unordered pairs per window; gray = insufficient support or undefined correlation. White = descriptive zero contour.',ha='center',fontsize=19,linespacing=1.8)
    save_figure(fig,output,f'spearman_2d_{suffix}')
    pd.DataFrame(records).to_csv(output/f'local_spearman_{suffix}.csv',index=False)


def draw_3d_landscape(frames,output):
    """Joint 3D neighborhoods, not folded 2D marginal maps."""
    from scipy.spatial import cKDTree
    data=pair_data(frames)
    keys=['spatial','ontology','morphology']
    widths=np.array([.10,.10,.20])
    grid=np.array(np.meshgrid(np.linspace(0,1,21),np.linspace(0,1,21),np.linspace(-1,1,21),indexing='ij')).reshape(3,-1).T
    records=[]
    fig=plt.figure(figsize=(16,24))
    for panel,mode in enumerate(('all','nonzero'),1):
        d=data if mode=='all' else data.loc[data.connection!=0]
        tree=cKDTree(d[keys].to_numpy()/widths)
        for point,ids in zip(grid,tree.query_ball_point(grid/widths,1)):
            g=d.iloc[ids]; count=g.pair.nunique()
            value=rho(g.connection.to_numpy(),g.gene.to_numpy()) if count>=30 else np.nan
            records.append(dict(mode=mode,**dict(zip(keys,point)),rho=value,n_pairs=count,n_directed=len(g)))
        table=pd.DataFrame(records); v=table.loc[(table['mode']==mode)&table.rho.notna()]
        ax=fig.add_subplot(2,1,panel,projection='3d')
        im=ax.scatter(v.spatial,v.ontology,v.morphology,c=v.rho,cmap='RdBu_r',vmin=-.6,vmax=.6,s=34,alpha=1,depthshade=False)
        ax.set(xlim=(0,1),ylim=(0,1),zlim=(-1,1),title=f'{NAMES[mode]} | {len(d):,} directed pairs')
        ax.set_xlabel('Spatial closeness', labelpad=42, fontsize=28)
        ax.set_ylabel('Ontological similarity', labelpad=46, fontsize=28)
        ax.set_zlabel('Morphological similarity',labelpad=52,fontsize=28)
        ax.title.set_fontsize(40)
        ax.tick_params(labelsize=30, pad=18);
        ax.set_xticks([0,.25,.5,.75,1])
        ax.set_yticks([0,.25,.5,.75,1])
        ax.set_zticks([-1,-.5,0,.5,1])
        # Intermediate ticks use 80% of the 30 pt main-tick size.
        for axis, smaller in ((ax.xaxis, (.25,.75)),
                              (ax.yaxis, (.25,.75)),
                              (ax.zaxis, (-.5,.5))):
            for value, tick in zip(axis.get_majorticklocs(), axis.get_major_ticks()):
                size = 24 if any(np.isclose(value, v) for v in smaller) else 30
                tick.label1.set_fontsize(size)
                tick.label2.set_fontsize(size)
        ax.view_init(elev=22,azim=-65)
        ax.grid(True)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
            axis.pane.fill=False
            axis._axinfo['grid'].update(color='#808080', linewidth=1.0)
            axis.line.set_linewidth(2.2)
        ax.set_box_aspect((1,1,1))
    fig.subplots_adjust(left=.03,right=.81,top=.92,bottom=.19,hspace=.45)
    add_landscape_colorbar(fig, limit=.6, extend='both')
    fig.suptitle('Joint 3D connectivity–transcriptome coupling',fontsize=40)
    fig.text(.5,.04,'109 matched regions. Each point: local Spearman(connectivity, transcriptomic similarity).\nEllipsoid half-widths: spatial 0.10 / ontological 0.10 / morphological 0.20; at least 30 unordered pairs.\nUnsupported locations omitted. Colors saturate at ±0.6; values are not significance tests.',ha='center',fontsize=20)
    save_figure(fig,output,'spearman_3d_joint')
    pd.DataFrame(records).to_csv(output/'local_spearman_3d.csv',index=False)


def main():
    output = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional/linear')
    connection_185 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    gene_185 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    spatial_185 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv')
    ontology_185 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185_normalized_diagonalmax.csv')
    connection_109 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv')
    gene_109 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv')
    morphology_109 = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv')
    output = output / ('scheme1_overlay' if VERSION == 1 else 'scheme2_weighted_bubbles')
    output.mkdir(parents=True,exist_ok=True)
    reference=pd.read_csv(connection_185,index_col=0).to_numpy(dtype=float)
    assert reference.shape==(185,185) and np.isfinite(reference).all()
    threshold=float(reference.mean()+3*reference.std(ddof=0))
    specs=[('spatial','Spatial closeness',185,gene_185,connection_185,spatial_185,0),
           ('ontology','Ontological similarity',185,gene_185,connection_185,ontology_185,0),
           ('morphology','Morphological similarity',109,gene_109,connection_109,morphology_109,-1)]
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
                        'font.size':17,'axes.labelsize':19,'axes.titlesize':20,'axes.unicode_minus':False})
    rng=np.random.default_rng(SEED)
    results=[]
    raw={}
    aligned={}
    fits=[]
    for key,label,n,gp,cp,kp,lower in specs:
        frames={k:pd.read_csv(p,index_col=0) for k,p in {'gene':gp,'connection':cp,key:kp}.items()}
        labels=frames['gene'].index
        assert len(labels)==n
        for k,f in frames.items():
            assert f.index.is_unique and f.columns.is_unique
            assert set(f.index)==set(f.columns)==set(labels)
            frames[k]=f.loc[labels,labels].astype(float)
        raw[key]=pair_data(frames)
        aligned[key]=frames
        edges=np.linspace(lower,1,11)
        tables=summarize(frames,key,edges,threshold,rng)
        for mode,t in tables.items():
            t['strong_threshold_reference_185']=threshold
            t.to_csv(output/f'{key}_{mode}_summary.csv',index=False,encoding='utf-8-sig')
            if VERSION == 2:
                fits.append(dict(dimension=key,mode=mode,weight='n_directed_connections',**fit_bins(t)))
        results.append((key,label,edges,tables))
        print(key,{m:int(t.n_directed_connections.sum()) for m,t in tables.items()},flush=True)
    draw_overlay(results,raw,threshold,output)
    morphology=aligned['morphology']
    labels=morphology['gene'].index
    spatial=aligned['spatial']['spatial'].loc[labels,labels]
    ontology=aligned['ontology']['ontology'].loc[labels,labels]
    draw_3d_landscape(dict(morphology,spatial=spatial,ontology=ontology),output)
    draw_landscape(dict(morphology,spatial=spatial),output,'spatial','morphology')
    draw_landscape(dict(aligned['spatial'],ontology=aligned['ontology']['ontology']),output,'spatial','ontology')
    draw_landscape(dict(morphology,ontology=ontology),output,'ontology','morphology')
    pd.DataFrame(fits).to_csv(output/'weighted_fit_summary.csv',index=False)
    print(f'Figures saved to {output}',flush=True)

if __name__=='__main__':
    main()


