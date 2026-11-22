"""Plot original within/between outputs without rerunning bootstrap.

Defaults retain the original Linux result paths. Run the two original scripts
first, then run this script. Optional --ols-dir/--logistic-dir/--out permit a
local rendering of the same result tables. Dependencies: numpy pandas scipy
matplotlib. All beta values use raw G units, not per-0.1 units.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/csy/TranscriptomicConnectome')
OLS_DIR = ROOT / 'pics/Zhuang-ABCA/ols_results/13'
LOGISTIC_DIR = ROOT / 'pics/Zhuang-ABCA/logistic_results/13'
OUT = ROOT / 'pics/Zhuang-ABCA/within_between_figures/13'
ORDER = ['Isocortex','OLF','HPF','CTXsp','STR','PAL','TH','HY','MB','P','MY','CBX','CBN']
PANEL_FONT = 22 * 1.2  # Identical size for every text element in counts and beta panels.

def panel_fonts(fig, ax):
    from matplotlib.text import Text
    for obj in fig.findobj(match=Text):
        obj.set_fontsize(PANEL_FONT)
W, B = '#c72732', '#3375ad'

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -np.asarray(z)))

def enlarge_fonts(fig):
    # Enlarge all text, including inset labels and footnotes, consistently.
    from matplotlib.text import Text
    for obj in fig.findobj(match=Text):
        obj.set_fontsize(obj.get_fontsize() * 1.5625)

def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_color('#000000')
        spine.set_linewidth(4 * plt.rcParams['axes.linewidth'])
    ax.tick_params(axis='both', which='major', width=4 * plt.rcParams['xtick.major.width'], color='#000000', pad=10)
    ax.tick_params(axis='both', which='minor', width=4 * plt.rcParams['xtick.minor.width'], color='#000000')

def save(fig, out, name, dpi):
    for ext in ['png','svg','pdf']:
        fig.savefig(out / f'{name}.{ext}', dpi=dpi, bbox_inches='tight')
    fig.savefig(out / f'{name}_preview.png', dpi=110, bbox_inches='tight')
    plt.close(fig)

def load(ols, logistic):
    od = pd.read_csv(ols / 'analysis_pairs.csv').rename(columns={'gene_similarity':'G'})
    ld = pd.read_csv(logistic / 'pair_predictions.csv')
    c = pd.read_csv(ols / 'coefficients.csv').set_index('term').estimate
    ob = c.loc[['intercept','beta_W','beta_B']].to_numpy()
    lb = np.array(json.loads((logistic / 'audit.json').read_text())['raw_coefficients'])
    for d, beta, key in [(od,ob,'log_connectivity'), (ld,lb,'Y')]:
        assert set(d.structure) == set(ORDER)
        assert np.allclose(d.G, d.G_within+d.G_between)
        X = np.column_stack([np.ones(len(d)), d.G_within, d.G_between])
        if key == 'log_connectivity':
            assert np.allclose(np.linalg.lstsq(X,d[key],rcond=None)[0], beta)
        else:
            assert np.max(np.abs(X.T @ (d.Y-sigmoid(X@beta)))) < 1e-5
    assert ld.Y.sum() == len(od)
    return od, ld, ob, lb

def slopes(d, beta, model, out, dpi, src):
    logistic = model == 'logistic'
    a,w,b = beta
    link = sigmoid if logistic else lambda z:z
    fig, ax = plt.subplots(figsize=(17.5,18))
    x = np.linspace(d.G.min(),d.G.max(),400)
    reference = d.G.mean()
    if logistic:
        scaled = np.load(src/'bootstrap_structure.npy')
        draws = np.column_stack([scaled[:,0]-8*scaled[:,2],10*scaled[:,1],10*scaled[:,2]])
    else:
        draws = pd.read_csv(src/'structure_bootstrap.csv')[['intercept','beta_W','beta_B']].to_numpy()
    draws = draws[np.isfinite(draws).all(axis=1)]
    ax.plot(x,link(a+b*reference+w*(x-reference)),color=W,lw=7.4,
            label=fr'Regional: {w:.2f}',zorder=5)
    ax.plot(x,link(a+b*x),color='#666666',ls='--',lw=6,
            label=fr'Structural: {b:.2f}',zorder=6)
    ax.set(xlabel='Transcriptomic similarity (G)',
           ylabel=r'Nonzero connection probability: $P(C>0)$' if logistic else r'Positive connection strength: $\ln(C)$',
           title='')
    ax.set_title(('Logistic' if logistic else 'OLS') + ': regional and structural\nrelationships',fontsize=25,pad=18)
    ax.xaxis.label.set_fontsize(23)
    # Cap the long logistic label to avoid clipping at the top of the canvas.
    ax.yaxis.label.set_fontsize(19.2 if logistic else 23)
    ax.tick_params(labelsize=21)
    ax.margins(y=.09)
    ax.legend(loc='upper left',fontsize=21)
    coefficient_inset(ax,d,beta,draws,model,out)
    note = 'Red: regional curve at mean G; gray: regional deviation = 0.'
    note += '\nInset: 95% structure-bootstrap CI;\ntwo-sided cluster CR1 t tests (df = 12).'
    note += '\nUnadjusted p values; CI and tests use different methods.'
    if logistic: note += '\nBeta: log-odds scale.'
    fig.text(.12,.02,note,fontsize=16,va='bottom')
    style_axes(ax)
    from matplotlib.text import Text
    for obj in fig.findobj(match=Text):
        obj.set_fontsize(obj.get_fontsize() * 1.2)
    enlarge_fonts(fig)
    fig.subplots_adjust(left=.18,right=.97,bottom=.24,top=.89)
    name = f'{model}_slopes'
    save(fig,out,name,dpi)
    pd.DataFrame({'G':x,'Regional':link(a+b*reference+w*(x-reference)),
                  'Structural':link(a+b*x)}).to_csv(out/f'{name}_values.csv',index=False)



def coefficient_inset(ax,d,beta,draws,model,out):
    from scipy.stats import t
    X=np.column_stack([np.ones(len(d)),d.G_within,d.G_between])
    pred=sigmoid(X@beta) if model=='logistic' else X@beta
    y=d.Y.to_numpy() if model=='logistic' else d.log_connectivity.to_numpy()
    residual=y-pred
    bread=np.linalg.inv(X.T@((pred*(1-pred))[:,None]*X)) if model=='logistic' else np.linalg.inv(X.T@X)
    levels=d.structure.unique(); K=len(levels); N=len(d)
    scores=np.array([X[d.structure==k].T@residual[d.structure==k] for k in levels])
    cov=bread@(scores.T@scores)@bread*(K/(K-1))*((N-1)/(N-3))
    rows=[]
    for term,c in [('R',[0,1,0]),('S',[0,0,1]),('R-S',[0,1,-1])]:
        c=np.array(c); est=float(c@beta); lo,hi=np.quantile(draws@c,[.025,.975])
        se=float(np.sqrt(c@cov@c)); stat=est/se; pval=float(2*t.sf(abs(stat),K-1))
        rows.append(dict(term=term,estimate=est,low95=lo,high95=hi,p_value=pval,
                         cluster_CR1_se=se,t_statistic=stat,df=K-1,valid_bootstrap=len(draws)))
    table=pd.DataFrame(rows)
    table.to_csv(out/f'{model}_inset_statistics.csv',index=False)
    ins=ax.inset_axes([.50,.11,.48,.34],zorder=10)
    ins.set_facecolor('white')
    for spine in ins.spines.values(): spine.set_visible(True)
    style_axes(ins)
    lower=min(0,table.low95.min()); upper=max(0,table.high95.max()); span=upper-lower
    ins.set_xlim(lower-.08*span,upper+.08*span)
    ins.set_ylim(-.65,3.0)
    for row,ypos,color in zip(rows,[2,1,0],[W,'#666666','#75479b']):
        ins.plot([row['low95'],row['high95']],[ypos,ypos],color=color,lw=8)
        ins.scatter(row['estimate'],ypos,color=color,s=112,linewidths=4 * plt.rcParams['lines.linewidth'],zorder=3)
        ins.text(.99,(ypos+.65)/3.65+.09,
                 f"{row['estimate']:.2f}; p={row['p_value']:.3f}",
                 transform=ins.transAxes,ha='right',va='center',fontsize=15,
                 bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    ins.axvline(0,color='.5',ls='--',lw=4)
    ins.set_yticks([2,1,0],['R','S','R−S'])
    ins.tick_params(labelsize=15)
    ins.set_title('Coefficients and tests',fontsize=18,pad=9)
    ins.set_xlabel('Beta (log-odds)' if model=='logistic' else 'Beta',fontsize=16,labelpad=4)


def counts(od,ld,out,dpi):
    positive = od.groupby('structure').size().reindex(ORDER)
    total = ld.groupby('structure').size().reindex(ORDER)
    assert (positive <= total).all()
    fig,ax = plt.subplots(figsize=(17.5,17.5))
    pos=np.arange(13)
    ax.barh(pos,total,color='#a6cee3',height=.72,label='All pairs')
    ax.barh(pos,positive,color='#59ad80',height=.44,label='Connected pairs')
    for i,(p,t) in enumerate(zip(positive,total)):
        ax.text(t+16,i,f'{p} / {t}',va='center',fontsize=11)
    ax.set(yticks=pos,yticklabels=ORDER,xlabel='Directed pair count',xlim=(0,1800),
           title='Region pair distributions',xticks=[0,600,1200,1800])
    ax.invert_yaxis()
    ax.legend(loc='lower right',fontsize=11)
    fig.text(.5,.015,'Labels: connected / all pairs.\nConnected pairs are a subset of all pairs.',ha='center')
    style_axes(ax)
    panel_fonts(fig,ax)
    enlarge_fonts(fig)
    fig.tight_layout(rect=(0,.12,1,1), pad=1.5)
    save(fig,out,'pair_counts_overlay',dpi)
    pd.DataFrame({'structure':ORDER,'OLS_positive':positive.values,'Logistic_all':total.values}).to_csv(out/'pair_counts.csv',index=False)

def influence(src,beta,model,out,dpi):
    loo = pd.read_csv(src/'leave_one_structure_out.csv')
    if model == 'logistic':
        loo=loo.set_index('omitted').reindex(ORDER)
        w,b=10*loo.within_per_0_1,10*loo.between_per_0_1
    else:
        loo=loo.set_index('omitted_structure').reindex(ORDER)
        w,b=loo.beta_W,loo.beta_B
    assert w.notna().all() and b.notna().all()
    fig,ax=plt.subplots(figsize=(17.5,17.5))
    y=np.arange(13)
    ax.scatter(w,y-.12,c=W,s=1040 * 0.9**4,linewidths=4 * plt.rcParams['lines.linewidth'],label=r'Regional: $\beta_R$',zorder=3)
    ax.scatter(b,y+.12,c=B,s=1040 * 0.9**4,linewidths=4 * plt.rcParams['lines.linewidth'],marker='s',label=r'Structural: $\beta_S$',zorder=3)
    ax.axvline(beta[1],color=W,ls='--',lw=6,alpha=.7)
    ax.axvline(beta[2],color=B,ls='--',lw=6,alpha=.7)
    ax.axvline(0,color='.6',lw=4,zorder=0)
    ax.set(yticks=y,yticklabels=ORDER,xlabel=r'Coefficient $\beta$ (per unit G)',
           ylabel='Omitted structure',title=model.upper()+' : leave-one-structure-out\ncoefficients')
    ax.invert_yaxis()
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=11)
    ax.set_title(ax.get_title(),pad=105)
    fig.text(.5,.015,'Dashed lines: full-sample coefficients.\nPoints: refits after omission.',ha='center')
    style_axes(ax)
    panel_fonts(fig,ax)
    enlarge_fonts(fig)
    fig.tight_layout(rect=(0,.12,1,1), pad=1.5)
    save(fig,out,f'{model}_influence_beta',dpi)
    pd.DataFrame({'omitted_structure':ORDER,'beta_W':w.values,'beta_B':b.values}).to_csv(out/f'{model}_influence_beta.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ols-dir',type=Path,default=OLS_DIR)
    p.add_argument('--logistic-dir',type=Path,default=LOGISTIC_DIR)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dpi',type=int,default=600)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':17,
                         'axes.labelsize':15,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    od,ld,ob,lb=load(args.ols_dir,args.logistic_dir)
    for model,d,beta,src in [('ols',od,ob,args.ols_dir),('logistic',ld,lb,args.logistic_dir)]:
        slopes(d,beta,model,args.out,args.dpi,src)
        influence(src,beta,model,args.out,args.dpi)
    counts(od,ld,args.out,args.dpi)
    (args.out/'render_audit.json').write_text(json.dumps(dict(ols_source=str(args.ols_dir.resolve()),
        logistic_source=str(args.logistic_dir.resolve()),ols_coefficients=ob.tolist(),logistic_coefficients=lb.tolist(),
        N_ols=len(od),N_logistic=len(ld),dpi=args.dpi),indent=2),encoding='utf-8')
    print(f'Saved five figures (PNG/SVG/PDF), previews and data to {args.out.resolve()}')

if __name__ == '__main__':
    main()
