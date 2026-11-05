"""Spearman 分箱分析；保留原始路径配置。直接运行 main()。
CI: 1000 次脑区对 cluster bootstrap 的 percentile 95% CI。
同一无序脑区对的两个方向共同抽样；仍不消除共享脑区的依赖。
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
COLORS = ['#246B9E', '#D47732', '#419379']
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
    # 每个无序脑区对最多两个方向，固定两列后移除缺失的第二方向。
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

def bubble(n):
    return 45*np.log10(np.maximum(np.asarray(n),1))

def series(ax,t,color,label,bubbles=False):
    v=t.loc[np.isfinite(t.spearman_rho)]
    ax.plot(v.midpoint,v.spearman_rho,color=color,lw=3,alpha=.8)
    ci_lower=t.ci_lower.copy()
    ci_upper=t.ci_upper.copy()
    if label == 'Strongly connected' and ax.get_gid() == 'ontology':
        # 仅在绘图时跨接 0.4–0.5 空箱；统计表中该箱的 CI 仍为缺失值。
        gap=np.isclose(t.lower,.4)&np.isclose(t.upper,.5)&(t.n_directed_connections==0)
        defined=np.isfinite(t.ci_lower)&np.isfinite(t.ci_upper)
        if defined.sum() >= 2:
            ci_lower.loc[gap]=np.interp(t.loc[gap,'midpoint'],t.loc[defined,'midpoint'],t.loc[defined,'ci_lower'])
            ci_upper.loc[gap]=np.interp(t.loc[gap,'midpoint'],t.loc[defined,'midpoint'],t.loc[defined,'ci_upper'])
    ax.fill_between(t.midpoint,ci_lower,ci_upper,color=color,alpha=.16,linewidth=0,zorder=1)
    # 直接画 CI 端点，允许 percentile CI 不包含点估计。
    c=v.loc[np.isfinite(v.ci_lower)&np.isfinite(v.ci_upper)]
    ax.vlines(c.midpoint,c.ci_lower,c.ci_upper,color=color,lw=1.4,alpha=.85)
    cap=(t.upper.max()-t.lower.min())*.006
    ax.hlines(c.ci_lower,c.midpoint-cap,c.midpoint+cap,color=color,lw=1.4)
    ax.hlines(c.ci_upper,c.midpoint-cap,c.midpoint+cap,color=color,lw=1.4)
    ax.scatter(v.midpoint,v.spearman_rho,s=bubble(v.n_directed_connections) if bubbles else 48,
               color=color,edgecolor='white',linewidth=.8,zorder=4,label=label)
    if VERSION == 2:
        f=fit_bins(t)
        if np.isfinite(f['slope']):
            xx=np.array([v.midpoint.min(),v.midpoint.max()])
            ax.plot(xx,f['slope']*xx+f['intercept'],color='#333333',ls='--',lw=3)
        r=f['weighted_correlation']
        ax.text(.03,.97,f'Weighted correlation coefficient = {r:.3f}' if np.isfinite(r) else 'Weighted correlation coefficient undefined',
                transform=ax.transAxes,va='top',fontsize=14,zorder=8,
                color='#C62828' if label == 'All' else 'black')
        ax.text(.97,.04,rf'$\mathit{{N}}$ = {t.n_directed_connections.sum():,}',
                transform=ax.transAxes,ha='right',fontsize=15,fontfamily='DejaVu Sans')

def style(ax,label,edges):
    ax.set(xlabel=label,xlim=(edges[0],edges[-1]))
    # Each panel includes all estimates, confidence intervals and fitted values.
    ax.margins(y=.20)
    ax.autoscale_view(scalex=False,scaley=True)
    limits=ax.get_ylim()
    ax.axhline(0,color='#939BA3',ls=':',lw=2)
    ax.set_ylim(limits)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_linewidth(2)
    ax.set_xticks(np.arange(.2,1.01,.2) if label=='Ontological similarity' else np.linspace(edges[0],edges[-1],6))
    ax.tick_params(labelsize=13,width=2,length=6)

def shade_zero_quadrants(ax, table):
    """以分箱相关系数折线与零线的交点分区，仅绘制淡色底色。"""
    from matplotlib.patches import Rectangle
    valid=table.loc[np.isfinite(table.spearman_rho)]
    x=valid.midpoint.to_numpy()
    y=valid.spearman_rho.to_numpy()
    crossing=np.flatnonzero(y[:-1]*y[1:] < 0)
    if len(crossing) != 1:
        raise ValueError('Expected exactly one zero crossing in spatial All curve')
    i=crossing[0]
    split=float(x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i]))
    xmin,xmax=ax.get_xlim()
    ymin,ymax=ax.get_ylim()
    regions=[(xmin,0,split-xmin,ymax,'#EDF4FB'),
             (split,0,xmax-split,ymax,'#EDF7EF'),
             (xmin,ymin,split-xmin,-ymin,'#FCF0EB'),
             (split,ymin,xmax-split,-ymin,'#F4EFF9')]
    for left,bottom,width,height,color in regions:
        ax.add_patch(Rectangle((left,bottom),width,height,facecolor=color,
                               edgecolor='none',linewidth=0,zorder=-5))
    print(f'Spatial All zero crossing: x = {split:.6f}',flush=True)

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
    fits=[]
    for key,label,n,gp,cp,kp,lower in specs:
        frames={k:pd.read_csv(p,index_col=0) for k,p in {'gene':gp,'connection':cp,key:kp}.items()}
        labels=frames['gene'].index
        assert len(labels)==n
        for k,f in frames.items():
            assert f.index.is_unique and f.columns.is_unique
            assert set(f.index)==set(f.columns)==set(labels)
            frames[k]=f.loc[labels,labels].astype(float)
        edges=np.linspace(lower,1,11)
        tables=summarize(frames,key,edges,threshold,rng)
        for mode,t in tables.items():
            t['strong_threshold_reference_185']=threshold
            t.to_csv(output/f'{key}_{mode}_summary.csv',index=False,encoding='utf-8-sig')
            if VERSION == 2:
                fits.append(dict(dimension=key,mode=mode,weight='n_directed_connections',**fit_bins(t)))
        results.append((key,label,edges,tables))
        print(key,{m:int(t.n_directed_connections.sum()) for m,t in tables.items()},flush=True)
    rows=1 if VERSION == 1 else 3
    fig,axes=plt.subplots(rows,3,figsize=(18,5.8) if VERSION==1 else (24,17),squeeze=False)
    for col,(key,label,edges,tables) in enumerate(results):
        plot_edges=edges[2:] if key=='ontology' else edges
        if VERSION==1:
            ax=axes[0,col]
            for k,mode in enumerate(MODES):
                series(ax,tables[mode],COLORS[k],NAMES[mode])
            style(ax,label,plot_edges)
            ax.set_title(label,pad=14)
        else:
            for row,mode in enumerate(MODES):
                ax=axes[row,col]
                ax.set_gid(key)
                series(ax,tables[mode],COLORS[row],NAMES[mode],True)
                style(ax,label,plot_edges)
                if key == 'spatial' and mode == 'all':
                    shade_zero_quadrants(ax,tables[mode])
                ax.set_title(f'{label} | {NAMES[mode]}',fontsize=21,pad=16)
        for row in range(rows):
            axes[row,col].set_ylabel('Spearman $\\rho$' if col==0 else '')
    if VERSION==1:
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False)
        fig.suptitle('Connectivity and transcriptomic similarity',fontsize=21,y=.99)
        fig.text(.5,.025,'Shading and vertical bars: 95% pair-cluster bootstrap CI (1,000 resamples)',ha='center',fontsize=11)
        fig.subplots_adjust(left=.055,right=.985,bottom=.16,top=.77,wspace=.26)
    else:
        # 图例线宽为实际拟合线的 2 倍；点直径为实际气泡的 2 倍（面积 4 倍）。
        handles=[Line2D([],[],color='#333333',ls='--',lw=6,label='Linear fit weighted by n')]
        handles += [Line2D([],[],ls='none',marker='o',markersize=2*np.sqrt(bubble(n)),
                           color='#777777',markeredgecolor='white',markeredgewidth=1.6,
                           label=f'n = {n:,}') for n in [10,100,1000,10000]]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=5,frameon=False,fontsize=17)
        fig.suptitle('Connectivity–transcriptome Spearman correlations across three dimensions',fontsize=34,y=.995)
        fig.subplots_adjust(left=.055,right=.985,bottom=.055,top=.85,wspace=.25,hspace=.58)
        pd.DataFrame(fits).to_csv(output/'weighted_fit_summary.csv',index=False,encoding='utf-8-sig')
    name='spearman_overlay_1x3' if VERSION==1 else 'spearman_weighted_bubbles_3x3'
    fig.savefig(output/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(output/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(output/f'{name}_preview.png',dpi=100,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    main()
