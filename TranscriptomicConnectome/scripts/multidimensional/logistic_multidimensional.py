"""Standalone reproduction from the five original CSV matrices.
Dependencies: numpy pandas scipy statsmodels scikit-learn matplotlib threadpoolctl.
Full fit: all-valid-pair z scores (ddof=0), shared-endpoint dyadic sandwich,
normal 95% intervals without finite-sample correction.
Removal: paired 3 x 5-fold held-out-source CV; training excludes either endpoint
in the held-out node group; training-only scaling; original 1e-10 numerical ridge.
Contribution intervals condition on OOF predictions, excluding refitting uncertainty.
No nonlinear terms, tuning, or gene+ontology joint removal.
"""
from pathlib import Path
import json, hashlib, os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
threadpool_limits(1)

TASK = 'existence'
MODEL = 'existence_logit'
def plot_model_results(folder, table, summary, metrics):
    """Draw this model independently; no shared plotting module is required."""
    from matplotlib.legend_handler import HandlerErrorbar
    from matplotlib.container import ErrorbarContainer
    from matplotlib.ticker import MaxNLocator
    ORDER = ['spatial', 'transcriptome', 'morphology', 'ontology']
    LABELS = ['Spatial', 'Transcriptomic', 'Morphology', 'Ontology']
    BLUE, RED = '#2863a5', '#d62728'
    idx = 0
    model_name = 'Logistic'
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'font.size': 36, 'axes.titlesize': 44, 'axes.labelsize': 40,
        'xtick.labelsize': 34, 'ytick.labelsize': 44, 'axes.linewidth': 3,
        'axes.titlepad': 28, 'legend.fontsize': 34, 'legend.frameon': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(36, 15), sharey=True)
    # Preserve exactly half the previous physical gap despite the wider canvas.
    gap_inches = (30 * (.975 - .18) * .18 / (2 + .18)) / 2
    panel_span_inches = 36 * (.975 - .15)
    spacing = 2 * gap_inches / (panel_span_inches - gap_inches)
    fig.subplots_adjust(left=.15, right=.975, bottom=.12, top=.77, wspace=spacing)
    fig.suptitle(model_name + ': coefficients and independent contributions', fontsize=48, y=.97)
    yy = np.arange(4)[::-1]
    for ax, kind in zip(axes, ['coefficients', 'contributions']):
        ax.set_title('Coefficients' if kind=='coefficients' else 'Independent contributions')
        ax.vlines(0, -.55, 3.35 if kind=='coefficients' else 3.4,
                  color='#888888', lw=3, ls='--', zorder=1)
        if kind=='coefficients':
            t = table.set_index('term').loc[ORDER]
            values = t.coefficient.to_numpy()
            ax.hlines(yy, t.ci95_low, t.ci95_high,
                      colors=BLUE, lw=7, zorder=2)
            ax.scatter(values, yy, color='black', s=196, zorder=3)
            ax.set_xlabel('Standardized coefficient')
            info = (f"McFadden pseudo-$R^2$ = {metrics['logit_McFadden_R2']:.4f}\n"
                    f"AUC = {metrics['logit_AUC_in_sample']:.3f}; $N$ = {metrics['n_model1']:,}"
                    if idx==0 else f"$R^2$ = {metrics['ols_R2']:.4f}\n$N$ = {metrics['positive_pairs']:,}")
            ax.text(.02, .93, info, transform=ax.transAxes, va='top',
                    fontsize=34, linespacing=1.5)
            ax.set_ylim(-.55, 4.25)
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        else:
            t = summary.set_index('variant').loc[['minus_'+f for f in ORDER]]
            values = t.contribution.to_numpy()
            ax.errorbar(values, yy, xerr=[values-t.ci95_low, t.ci95_high-values],
                        fmt='o', color=BLUE, capsize=7, elinewidth=5,
                        capthick=3, markersize=14, markeredgewidth=2, zorder=3)
            ax.set_xlabel('Increase in validation log loss' if idx==0
                          else 'Decrease in validation $R^2$')
            ax.set_ylim(-.55, 4.25)
        for value, y in zip(values, yy):
            label = f'{value:.5f}' if kind=='contributions' and idx==0 else f'{value:.3f}'
            ax.annotate(label, (value, y), xytext=(0, 16), textcoords='offset points',
                        ha='center', va='bottom', fontsize=40, zorder=5)
        lo, hi = min(0, t.ci95_low.min()), max(0, t.ci95_high.max())
        pad = (hi-lo)*.16
        ax.set_xlim(lo-pad, hi+pad)
        ax.set_yticks(yy, LABELS)
        ax.tick_params(length=9, width=3)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].tick_params(axis='y', labelleft=False, left=False)
    handles = [Line2D([], [], color=BLUE, lw=14, marker='o',
                      markerfacecolor='black', markeredgecolor='black', markersize=28,
                      label='Coefficient: 95% dyadic-robust interval')]
    handle = axes[1].errorbar([], [], xerr=[], fmt='o', color=BLUE,
                             markersize=28, elinewidth=10, capsize=14,
                             capthick=6, markeredgewidth=4,
                             label='Contribution: 95% conditional dyadic interval')
    handles.append(handle)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.56, .90),
               ncol=2, columnspacing=2.0, frameon=False, handlelength=2.4, labelspacing=.45,
               fontsize=36,
               handler_map={ErrorbarContainer: HandlerErrorbar(xerr_size=1.2)})
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(folder/f'{model_name.lower()}_coefficients_and_contributions.{ext}',
                    dpi=600, facecolor='white')
    fig.savefig(folder/f'preview_{model_name.lower()}.png', dpi=65, facecolor='white')
    plt.close(fig)


def main():
    # Configure input and output paths here.
    ROOT = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA')
    OUT = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_results/5')
    OUT.mkdir(parents=True,exist_ok=True)
    FILES = {
     'transcriptome':'genetic/brain_region_correlation_1_109x109.csv',
     'spatial':'spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv',
     'ontology':'topological/topological_similarity_109x109_normalized_diagonalmax.csv',
     'morphology':'morphology/region_pearson_corr_zscore_109x109.csv',
     'W':'connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv'}
    frames = {k:pd.read_csv(ROOT/v,index_col=0) for k,v in FILES.items()}
    labels = frames['W'].index.tolist()
    audit = {}
    for k,d in frames.items():
     assert d.index.is_unique and d.columns.is_unique
     assert set(d.index)==set(labels)==set(d.columns) and d.shape==(109,109)
     frames[k]=d.loc[labels,labels].astype(float)
     a=frames[k].to_numpy()
     audit[k]={'file':str(ROOT/FILES[k]),'sha256':hashlib.sha256((ROOT/FILES[k]).read_bytes()).hexdigest(),'symmetric':bool(np.allclose(a,a.T,equal_nan=True)), 'nonfinite_offdiagonal':int((~np.isfinite(a[~np.eye(len(a),dtype=bool)])).sum())}
    i,j=np.where(~np.eye(len(labels),dtype=bool))
    data=pd.DataFrame({'source':[labels[x] for x in i],'target':[labels[x] for x in j],'i':i,'j':j,**{k:d.to_numpy()[i,j] for k,d in frames.items()}})
    valid=np.isfinite(data[list(FILES)]).all(axis=1)&(data.W>=0)
    excluded=data.loc[~valid].copy()
    data=data.loc[valid].copy()
    features=list(FILES)[:4]
    scaling=pd.DataFrame({'mean':data[features].mean(),'sd_ddof0':data[features].std(ddof=0)})
    assert (scaling.sd_ddof0>0).all()
    for k in features: data[k+'_z']=(data[k]-scaling.loc[k,'mean'])/scaling.loc[k,'sd_ddof0']
    data['A']=(data.W>0).astype(int)
    def dyadic_cov(scores,bread,df):
     # Each pair of observations sharing either endpoint is counted once,
     # including reciprocal directions. Subtract unordered-dyad score sums.
     node=np.zeros((len(labels),scores.shape[1]))
     np.add.at(node,df.i.to_numpy(),scores); np.add.at(node,df.j.to_numpy(),scores)
     keys=np.minimum(df.i,df.j)*len(labels)+np.maximum(df.i,df.j)
     _,codes=np.unique(keys,return_inverse=True)
     dyad=np.zeros((codes.max()+1,scores.shape[1])); np.add.at(dyad,codes,scores)
     meat=node.T@node-dyad.T@dyad
     cov=bread@meat@bread
     assert np.linalg.eigvalsh(cov).min()>-1e-10
     return cov

    def fit(X,y,P,lam,task):
     # Average likelihood/SSE loss + lambda/2 times squared second differences.
     n=len(y); regularizer=lam*P+np.eye(X.shape[1])*1e-10
     if task=='strength': return np.linalg.solve(X.T@X/n+regularizer,X.T@y/n)
     b=np.zeros(X.shape[1]); b[0]=np.log(y.mean()/(1-y.mean()))
     def objective(b):
      eta=X@b; return np.mean(np.logaddexp(0,eta)-y*eta)+.5*b@regularizer@b
     for it in range(80):
      pr=expit(X@b); H=X.T@(X*(pr*(1-pr))[:,None])/n+regularizer; grad=X.T@(pr-y)/n+regularizer@b
      step=np.linalg.solve(H,grad); rate=1.; old=objective(b)
      while objective(b-rate*step)>old+1e-12 and rate>1e-6: rate*=.5
      b-=rate*step
      if np.max(np.abs(grad))<1e-7: break
     else: raise RuntimeError('Logistic convergence failure')
     return b

    def node_splits(data,k,seed):
     nodes=np.unique(np.r_[data.i,data.j]); order=np.random.default_rng(seed).permutation(nodes); mapping={int(node):idx%k for idx,node in enumerate(order)}
     sf=data.i.map(mapping).to_numpy(); tf=data.j.map(mapping).to_numpy()
     return [((sf!=fold)&(tf!=fold),sf==fold) for fold in range(k)]

    def response(data,task): return data.A.to_numpy(float) if task=='existence' else data.log_W.to_numpy()
    def loss(y,eta,task): return np.mean(np.logaddexp(0,eta)-y*eta) if task=='existence' else np.mean((y-eta)**2)
    def evaluate(y,eta,task):
     if task=='existence':
      p=expit(eta); return dict(logloss=log_loss(y,p),AUC=roc_auc_score(y,p),Brier=brier_score_loss(y,p))
     return dict(RMSE=np.sqrt(mean_squared_error(y,eta)),MAE=mean_absolute_error(y,eta),R2=r2_score(y,eta))


    X = sm.add_constant(data[[f+'_z' for f in features]])
    if TASK == 'existence':
        fit_full = sm.GLM(data.A, X, family=sm.families.Binomial()).fit()
        assert fit_full.converged
        model_data = data.copy()
        cov_full = dyadic_cov(fit_full.model.score_obs(fit_full.params), np.linalg.inv(-fit_full.model.hessian(fit_full.params)), model_data)
    else:
        model_data = data[data.A == 1].copy()
        X = X.loc[model_data.index]
        fit_full = sm.OLS(np.log(model_data.W), X).fit()
        cov_full = dyadic_cov(X.to_numpy()*fit_full.resid.to_numpy()[:,None], np.linalg.inv(X.T@X), model_data)
    b = fit_full.params.to_numpy()
    se = np.sqrt(np.diag(cov_full))
    table = pd.DataFrame(dict(model=MODEL, term=['intercept']+features, coefficient=b, dyadic_se=se, ci95_low=b-stats.norm.ppf(.975)*se, ci95_high=b+stats.norm.ppf(.975)*se))
    table.to_csv(OUT/'coefficients.csv', index=False)
    scaling.to_csv(OUT/'standardization.csv')
    (OUT/'input_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    metrics = dict(n_model1=len(data), positive_pairs=int(data.A.sum()), logit_McFadden_R2=0., logit_AUC_in_sample=0., ols_R2=0.)
    if TASK == 'existence':
        metrics.update(logit_McFadden_R2=float(1-fit_full.llf/fit_full.llnull), logit_AUC_in_sample=float(roc_auc_score(data.A,fit_full.predict(X))))
    else:
        metrics.update(ols_R2=float(fit_full.rsquared))
    (OUT/'metrics.json').write_text(json.dumps({k:v for k,v in metrics.items() if not (TASK=='existence' and k=='ols_R2') and not (TASK=='strength' and k.startswith('logit_'))},indent=2),encoding='utf-8')
    model_data['log_W'] = np.log(model_data.W.where(model_data.W>0))
    model_data = model_data.reset_index(drop=True)
    FEATURES = features
    y = response(model_data, TASK)
    variants = {'full':None, **{'minus_'+f:f for f in features}}
    losses = {v:[] for v in variants}
    repeats, folds = [], []
    for seed in [20261010,20261011,20261012]:
        predictions = {v:np.full(len(y),np.nan) for v in variants}
        for fold,(train,test) in enumerate(node_splits(model_data,5,seed)):
            tr,te = model_data.loc[train],model_data.loc[test]
            assert not set(te.i)&set(np.r_[tr.i,tr.j])
            # CV scaling is fitted only on this task's training pairs, as before.
            mean,sd = tr[features].mean(),tr[features].std(ddof=0)
            if (sd<=0).any(): raise ValueError('Constant training predictor')
            train_x = np.column_stack([np.ones(len(tr)),((tr[features]-mean)/sd).to_numpy()])
            test_x = np.column_stack([np.ones(len(te)),((te[features]-mean)/sd).to_numpy()])
            for variant,drop in variants.items():
                keep = [0]+[k+1 for k,f in enumerate(features) if f!=drop]
                xx,vv = train_x[:,keep],test_x[:,keep]
                eta = vv@fit(xx,response(tr,TASK),np.zeros((len(keep),len(keep))),0.,TASK)
                predictions[variant][test] = eta
                folds.append(dict(task=TASK,seed=seed,fold=fold,variant=variant,**evaluate(response(te,TASK),eta,TASK)))
            print(f'{TASK}: seed {seed}, fold {fold+1}/5 complete',flush=True)
        for variant,eta in predictions.items():
            assert np.isfinite(eta).all()
            repeats.append(dict(task=TASK,seed=seed,variant=variant,**evaluate(y,eta,TASK)))
            losses[variant].append(np.logaddexp(0,eta)-y*eta if TASK=='existence' else (y-eta)**2)
        pd.DataFrame({'source':model_data.source,'target':model_data.target,'observed':y,**predictions}).to_csv(OUT/f'oof_linear_predictors_{seed}.csv',index=False)
    rows=[]
    for variant in list(variants)[1:]:
        delta = np.mean(np.array(losses[variant])-np.array(losses['full']),axis=0)
        if TASK=='strength': delta=delta/np.var(y)
        estimate=delta.mean(); centered=delta-estimate
        node=np.zeros(len(labels))
        np.add.at(node,model_data.i,centered); np.add.at(node,model_data.j,centered)
        keys=np.minimum(model_data.i,model_data.j)*len(labels)+np.maximum(model_data.i,model_data.j)
        _,codes=np.unique(keys,return_inverse=True)
        dyads=np.bincount(codes,weights=centered)
        variance=(node@node-dyads@dyads)/len(y)**2
        se=np.sqrt(variance) if variance>=0 else np.nan
        rows.append(dict(task=TASK,variant=variant,contribution=estimate,conditional_dyadic_se=se,ci95_low=estimate-1.95996398454*se,ci95_high=estimate+1.95996398454*se))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'contribution_summary.csv',index=False)
    pd.DataFrame(repeats).to_csv(OUT/'repeat_metrics.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'fold_metrics.csv',index=False)
    plot_model_results(OUT, table, summary, metrics)
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
