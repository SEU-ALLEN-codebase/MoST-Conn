"""Actual-data adjusted relationships and node-subsampling coefficient stability.
Original model scripts and their path configurations are not edited.
"""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[key] = '1'
import json, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import PercentFormatter
threadpool_limits(1)
HERE = Path(__file__).resolve().parent
OUT = HERE/'adjusted_relationships_stability'
KEYS = ['transcriptome', 'spatial', 'ontology', 'morphology']
NAMES = ['Transcriptomic', 'Spatial', 'Ontological', 'Morphological']
COLORS = ['#C99A16', '#549D80', '#8881C5', '#609CD0']
SEED, REPEATS = 20261109, 1000


def logistic_fit(x, y, initial=None):
    b = np.zeros(x.shape[1]) if initial is None else initial.copy()
    for _ in range(100):
        p = expit(x@b)
        grad = x.T@(y-p)
        h = x.T@(x*(p*(1-p))[:, None])
        step = np.linalg.solve(h, grad)
        old = np.sum(np.logaddexp(0, x@b)-y*(x@b))
        rate = 1.
        while rate > 1e-8:
            candidate = b+rate*step
            loss = np.sum(np.logaddexp(0, x@candidate)-y*(x@candidate))
            if loss <= old+1e-10:
                break
            rate *= .5
        b = candidate
        if np.max(np.abs(x.T@(y-expit(x@b))))/len(y) < 1e-10:
            return b
    raise RuntimeError('Logistic fit did not converge')


def load():
    audit = json.loads((HERE/'logistic_results/input_audit.json').read_text())
    frames = {}
    for key, info in audit.items():
        path = Path(info['file'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
        frames[key] = pd.read_csv(path, index_col=0)
    labels = frames['W'].index
    frames = {k: v.loc[labels, labels] for k, v in frames.items()}
    i, j = np.where(~np.eye(len(labels), dtype=bool))
    raw = np.column_stack([frames[k].to_numpy()[i, j] for k in KEYS])
    w = frames['W'].to_numpy()[i, j]
    valid = np.isfinite(raw).all(axis=1)&np.isfinite(w)&(w>=0)
    raw, w, i, j = raw[valid], w[valid], i[valid], j[valid]
    scaling = pd.read_csv(HERE/'logistic_results/standardization.csv', index_col=0).loc[KEYS]
    np.testing.assert_allclose(raw.mean(axis=0), scaling['mean'])
    np.testing.assert_allclose(raw.std(axis=0), scaling.sd_ddof0)
    x = np.column_stack([np.ones(len(w)), (raw-scaling['mean'].to_numpy())/scaling.sd_ddof0.to_numpy()])
    positive = w>0
    beta_l = logistic_fit(x, positive.astype(float))
    beta_o = np.linalg.lstsq(x[positive], np.log(w[positive]), rcond=None)[0]
    for model, b in [('logistic', beta_l), ('ols', beta_o)]:
        old = pd.read_csv(HERE/(model+'_results')/'coefficients.csv').set_index('term')
        np.testing.assert_allclose(b, old.loc[['intercept']+KEYS, 'coefficient'], atol=1e-8)
    return dict(x=x, raw=raw, w=w, i=i, j=j, positive=positive, labels=labels,
                scaling=scaling, beta_l=beta_l, beta_o=beta_o)


def dyadic_cov(x, y, b, i, j, n_nodes):
    p = expit(x@b)
    scores = x*(y-p)[:, None]
    bread = np.linalg.inv(x.T@(x*(p*(1-p))[:, None]))
    node = np.zeros((n_nodes, x.shape[1]))
    np.add.at(node, i, scores)
    np.add.at(node, j, scores)
    _, codes = np.unique(np.minimum(i,j)*n_nodes+np.maximum(i,j), return_inverse=True)
    dyad = np.zeros((codes.max()+1, x.shape[1]))
    np.add.at(dyad, codes, scores)
    return bread@(node.T@node-dyad.T@dyad)@bread


def enlarge_relationship_style(fig):
    """Scale every text artist by 1.8 and visible axis spines by 2."""
    from matplotlib.text import Text
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * 1.8)
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_linewidth(spine.get_linewidth() * 2)


def save(fig, stem):
    if stem in ('logistic_adjusted_relationships', 'ols_adjusted_relationships'):
        enlarge_relationship_style(fig)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT/f'{stem}.{ext}', dpi=600, facecolor='white')
    fig.savefig(OUT/f'{stem}_preview.png', dpi=120, facecolor='white')
    plt.close(fig)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False)


def annotate_p_value(ax, coefficient, dyadic_se):
    p_value = float(2 * norm.sf(abs(coefficient / dyadic_se)))
    p_text = f'{p_value:.2e}' if p_value < .001 else f'{p_value:.3f}'
    ax.text(.96, .06, f'p = {p_text}', transform=ax.transAxes,
            ha='right', va='bottom', color='black', fontsize=20.4)


def adjusted_logistic(d):
    x, b = d['x'], d['beta_l']
    cov = dyadic_cov(x, d['positive'].astype(float), b, d['i'], d['j'], len(d['labels']))
    old = pd.read_csv(HERE/'logistic_results/coefficients.csv').set_index('term')
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), old.loc[['intercept']+KEYS, 'dyadic_se'], atol=1e-8)
    fig = plt.figure(figsize=(22, 18))
    outer = fig.add_gridspec(2, 2, left=.11, right=.97, bottom=.20, top=.80, hspace=.65, wspace=.34)
    fig.suptitle('Logistic: adjusted probability relationships', fontsize=32.4, y=.97)
    fig.text(.085, .91, 'Average over the observed values of the other three dimensions;\n95% pointwise dyadic bands.', fontsize=18.0, va='top', linespacing=1.5)
    rows = []
    for k, (name, color) in enumerate(zip(NAMES, COLORS)):
        sub = outer[k//2, k%2].subgridspec(2, 1, height_ratios=[4, 1], hspace=.08)
        ax, hist = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        observed = d['raw'][:,k]
        display = (observed+1)/2 if k == 3 else observed
        grid = np.linspace(display.min(), display.max(), 101)
        means, lower, upper = [], [], []
        for v in grid:
            raw_v = 2*v-1 if k==3 else v
            xx = x.copy()
            xx[:,k+1] = (raw_v-d['scaling'].iloc[k]['mean'])/d['scaling'].iloc[k].sd_ddof0
            p = expit(xx@b)
            m = p.mean()
            g = (xx*(p*(1-p))[:,None]).mean(axis=0)
            variance = float(g@cov@g)
            assert variance > -1e-12
            se_logit = np.sqrt(max(variance, 0))/(m*(1-m))
            lo, hi = expit(logit(m)+np.array([-1,1])*norm.ppf(.975)*se_logit)
            means.append(m); lower.append(lo); upper.append(hi)
            rows.append(dict(dimension=KEYS[k],display_x=v,probability=m,ci95_low=lo,ci95_high=hi))
        ax.fill_between(grid, lower, upper, color=color, alpha=.20)
        ax.plot(grid, means, color=color, lw=3)
        ax.set(title=name, xlim=(0,1), ylim=(.33,.76), ylabel='Adjusted\nP(C > 0)')
        ax.text(.04,.94,f'$\\beta$ = {b[k+1]:.3f}',transform=ax.transAxes,va='top',color='black',fontsize=20.4)
        annotate_p_value(ax, b[k+1], float(old.loc[KEYS[k], 'dyadic_se']))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        edges = np.linspace(0,1,26)
        hist.hist(display, bins=edges, color=color, alpha=.22)
        hist.hist(display[d['positive']], bins=edges, color=color, alpha=.90)
        all_counts, _ = np.histogram(display, edges)
        positive_counts, _ = np.histogram(display[d['positive']], edges)
        assert all_counts.sum() == len(display)
        assert positive_counts.sum() == d['positive'].sum()
        pd.DataFrame(dict(lower=edges[:-1], upper=edges[1:], all_pairs=all_counts, positive_pairs=positive_counts)).to_csv(OUT/f'logistic_{KEYS[k]}_histogram_counts.csv',index=False)
        hist.set(xlim=(0,1), xlabel='Similarity / closeness (0–1)', ylabel='Pairs')
        hist.tick_params(labelsize=13.2, pad=12)
        hist.yaxis.get_offset_text().set_fontsize(11)
        clean(ax); clean(hist)
    fig.text(.085,.035,'Histograms: light = all off-diagonal pairs; dark = C > 0 pairs.\nCurves = adjusted model predictions.\n'
             'Morphological x = (raw correlation + 1)/2.\nCorrelated predictors can limit support for some adjusted combinations.',fontsize=14.4,linespacing=1.6)
    pd.DataFrame(rows).to_csv(OUT/'logistic_adjusted_probability.csv',index=False)
    save(fig,'logistic_adjusted_relationships')


def partial_ols(d):
    coefficients = pd.read_csv(HERE/'ols_results/coefficients.csv').set_index('term')
    x = d['x'][d['positive']]
    y = np.log(d['w'][d['positive']])
    fig, axes = plt.subplots(2,2,figsize=(22,18),sharey=True)
    fig.subplots_adjust(left=.11,right=.97,bottom=.23,top=.80,hspace=.55,wspace=.25)
    fig.suptitle('OLS: partial regression relationships',fontsize=32.4,y=.97)
    fig.text(.085,.91,'Both axes remove the linear effects of the other three dimensions;\nthe line slope equals the full-model coefficient.',fontsize=16.8, va='top', linespacing=1.5)
    exports = []
    display_audit = []
    display_limits = []
    for k,(ax,name,color) in enumerate(zip(axes.flat,NAMES,COLORS)):
        others = np.delete(x,k+1,axis=1)
        rx = x[:,k+1]-others@np.linalg.lstsq(others,x[:,k+1],rcond=None)[0]
        ry = y-others@np.linalg.lstsq(others,y,rcond=None)[0]
        beta = float(rx@ry/(rx@rx))
        np.testing.assert_allclose(beta,d['beta_o'][k+1],atol=1e-10)
        cmap = LinearSegmentedColormap.from_list('dimension',['#F8F8F8',color])
        lower, upper = np.quantile(ry, [.005, .995])
        visible = (ry >= lower) & (ry <= upper)
        display_limits.extend([lower, upper])
        display_audit.append(dict(dimension=KEYS[k], lower=lower, upper=upper, total=len(ry), shown=int(visible.sum()), hidden=int((~visible).sum())))
        ax.hexbin(rx[visible],ry[visible],gridsize=45,mincnt=1,cmap=cmap,norm=LogNorm(),linewidths=0,rasterized=True)
        ax.axhline(0,color='#B0B0B0',lw=.8)
        ax.axvline(0,color='#B0B0B0',lw=.8)
        endpoints = np.array([rx.min(),rx.max()])
        ax.plot(endpoints,beta*endpoints,color=color,lw=3)
        bins = pd.qcut(rx,12,duplicates='drop')
        t = pd.DataFrame(dict(rx=rx,ry=ry,bin=bins)).groupby('bin',observed=True).agg(rx=('rx','mean'),ry=('ry','mean'),n=('rx','size'))
        # Bin means remain in CSV but are not displayed.
        ax.set(title=name,xlabel=r'$X_j^z - \widehat{X_j^z}_{(-j)}$',ylabel=r'$\ln C - \widehat{\ln C}_{(-j)}$' if k%2==0 else '')
        ax.text(.04,.94,f'$\\beta$ = {beta:.3f}',transform=ax.transAxes,va='top',color='black',fontsize=20.4)
        if k == 1:
            left, right = ax.get_xlim()
            ax.set_xlim(left, right + .16*(right-left))
        annotate_p_value(ax, beta, float(coefficients.loc[KEYS[k], 'dyadic_se']))
        clean(ax)
        exports.append(pd.DataFrame(dict(dimension=KEYS[k],source=d['labels'][d['i'][d['positive']]],target=d['labels'][d['j'][d['positive']]],predictor_residual=rx,response_residual=ry)))
        t.to_csv(OUT/f'ols_{KEYS[k]}_partial_bin_means.csv',index=False)
    shared_lower, shared_upper = min(display_limits), max(display_limits)
    padding = .035*(shared_upper-shared_lower)
    axes.flat[0].set_ylim(shared_lower-padding, shared_upper+padding)
    pd.DataFrame(display_audit).to_csv(OUT/'ols_display_filter.csv',index=False)
    fig.text(.085,.04,'Display: central 99% of response residuals in each panel;\nall pairs retained for fitting and CSV export.\n'
             'Axes: observed value minus prediction from the other three dimensions\n(including an intercept).',fontsize=15.6,linespacing=1.6)
    pd.concat(exports,ignore_index=True).to_csv(OUT/'ols_partial_regression_points.csv',index=False)
    save(fig,'ols_adjusted_relationships')


def stability(d):
    n = len(d['labels']); keep_n = int(np.floor(.8*n))
    rng = np.random.default_rng(SEED)
    records, selections = [], []
    for repeat in range(REPEATS):
        selected = np.sort(rng.choice(n,keep_n,replace=False))
        nodes = np.zeros(n,dtype=bool); nodes[selected]=True
        mask = nodes[d['i']] & nodes[d['j']]
        positive = mask & d['positive']
        bl = logistic_fit(d['x'][mask],d['positive'][mask].astype(float),d['beta_l'])
        bo = np.linalg.lstsq(d['x'][positive],np.log(d['w'][positive]),rcond=None)[0]
        selections.append(dict(repeat=repeat,regions=';'.join(d['labels'][selected])))
        for model,b,nn in [('logistic',bl,int(mask.sum())),('ols',bo,int(positive.sum()))]:
            for key,v in zip(['intercept']+KEYS,b):
                records.append(dict(repeat=repeat,model=model,term=key,coefficient=v,n_nodes=keep_n,n_pairs=nn))
        if (repeat+1)%100==0:
            print(f'Node subsampling: {repeat+1}/{REPEATS} complete',flush=True)
    result = pd.DataFrame(records)
    result.to_csv(OUT/'node_subsampling_coefficients.csv',index=False)
    pd.DataFrame(selections).to_csv(OUT/'node_subsampling_regions.csv',index=False)
    summaries = []
    fig, axes = plt.subplots(1,2,figsize=(20,7))
    fig.subplots_adjust(left=.12,right=.97,bottom=.29,top=.73,wspace=.32)
    fig.suptitle('Coefficient stability across brain-region subsets',fontsize=31.2,y=.97)
    fig.text(.12,.85,f'{REPEATS:,} refits; {keep_n}/{n} regions per subset; all induced directed pairs retained; original z-score scale fixed.',fontsize=16.8)
    for ax,model,b in zip(axes,['logistic','ols'],[d['beta_l'],d['beta_o']]):
        values = [result.loc[(result.model==model)&(result.term==key),'coefficient'].to_numpy() for key in KEYS]
        yy = np.arange(4)[::-1]
        violins = ax.violinplot(values,positions=yy,vert=False,widths=.70,showextrema=False)
        for body,color in zip(violins['bodies'],COLORS):
            body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.35)
        ax.axvline(0,color='#888888',ls='--',lw=1.5)
        for y,key,v,color,full in zip(yy,KEYS,values,COLORS,b[1:]):
            lo,med,hi = np.quantile(v,[.025,.5,.975])
            ax.plot([lo,hi],[y,y],color=color,lw=3)
            ax.scatter([med],[y],color=color,s=45,zorder=4)
            ax.scatter([full],[y],color='black',marker='D',s=38,zorder=5)
            sign = np.mean(np.sign(v)==np.sign(full))
            ax.text(.99,y+.32,f'$\\beta$ = {full:.3f}',transform=ax.get_yaxis_transform(),ha='right',fontsize=14.4)
            summaries.append(dict(model=model,dimension=key,full_coefficient=full,median=med,q025=lo,q975=hi,positive_fraction=np.mean(v>0),same_sign_fraction=sign))
        ax.set(yticks=yy,yticklabels=NAMES,ylim=(-.6,3.7),title='Logistic' if model=='logistic' else 'OLS',
               xlabel='Standardized coefficient (log-odds / SD)' if model=='logistic' else 'Standardized coefficient (ln(C) / SD)')
        clean(ax)
    fig.text(.12,.07,'Black diamond: full-data coefficient. Colored dot: subset median. Bar: central 95% of subset estimates.\n'
             'These are subset-sensitivity distributions, not bootstrap confidence intervals. Labels show full-data coefficients.',fontsize=15.6,linespacing=1.6)
    pd.DataFrame(summaries).to_csv(OUT/'coefficient_stability_summary.csv',index=False)
    save(fig,'coefficient_stability_distributions')


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18.0,'axes.labelsize':19.2,'axes.titlesize':24.0,
                         'axes.linewidth':1.8,'xtick.labelsize':15.6,'ytick.labelsize':15.6,'svg.fonttype':'none','pdf.fonttype':42})
    d = load()
    adjusted_logistic(d); partial_ols(d); stability(d)
    (OUT/'run_metadata.json').write_text(json.dumps(dict(seed=SEED,repeats=REPEATS,n_regions=len(d['labels']),n_all_pairs=len(d['w']),n_positive_pairs=int(d['positive'].sum()),scaling='fixed original full-data z-scores',sampling='80% nodes without replacement, induced directed pairs'),indent=2))
    print('Saved:',OUT,flush=True)


if __name__=='__main__':
    main()
