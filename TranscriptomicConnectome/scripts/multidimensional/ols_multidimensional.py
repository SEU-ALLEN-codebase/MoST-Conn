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

TASK = 'strength'
MODEL = 'positive_log_strength'
ORDER = ['transcriptome', 'spatial', 'ontology', 'morphology']
LABELS = {'transcriptome': 'Transcriptomic', 'spatial': 'Spatial',
          'ontology': 'Ontological', 'morphology': 'Morphological'}
COLORS = {'transcriptome': '#C99A16', 'spatial': '#549D80',
          'ontology': '#8881C5', 'morphology': '#609CD0', 'shared': '#949CA8'}


def fit_score_decomposition(model_data, features, task, folder):
    """In-sample drop-one unique increments plus aggregate shared remainder.

    All reduced models use the full model's rows, scaling and intercept.
    Logistic partitions McFadden pseudo-R2, not response variance.
    Shared remainder may be negative under suppression; never clip it.
    This does not estimate interaction terms or causal synergy.
    """
    x = sm.add_constant(model_data[[f+'_z' for f in features]], has_constant='add')
    y = model_data.A if task == 'existence' else np.log(model_data.W)
    def fitted(columns):
        if task == 'existence':
            result = sm.GLM(y, x[columns], family=sm.families.Binomial()).fit()
            if not result.converged:
                raise RuntimeError('Decomposition logistic fit did not converge')
            return result
        return sm.OLS(y, x[columns]).fit()
    full = fitted(list(x.columns))
    def score(result):
        return float(1-result.llf/full.llnull) if task == 'existence' else float(result.rsquared)
    total = score(full)
    rows = []
    for feature in ORDER:
        reduced = score(fitted([c for c in x.columns if c != feature+'_z']))
        rows.append(dict(component=feature, value=total-reduced, reduced_score=reduced))
    rows.append(dict(component='shared', value=total-sum(r['value'] for r in rows),
                     reduced_score=np.nan))
    decomposition = pd.DataFrame(rows)
    decomposition['fraction_of_full_score'] = decomposition.value/total if total else np.nan
    decomposition['full_score'] = total
    decomposition['metric'] = 'McFadden pseudo-R2' if task == 'existence' else 'OLS R2'
    decomposition['n_pairs'] = len(y)
    np.testing.assert_allclose(decomposition.value.sum(), total, atol=1e-12)
    decomposition.to_csv(folder/'fit_score_decomposition.csv', index=False)
    return decomposition


def save_figure(fig, folder, stem, preview):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(folder/f'{stem}.{ext}', dpi=600, facecolor='white')
    fig.savefig(folder/preview, dpi=120, facecolor='white')
    plt.close(fig)


def plot_model_results(folder, table, summary, metrics, decomposition, scaling):
    """Raw-scale conditional predictions; other predictors fixed at scaling means."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    model_name = 'Logistic' if TASK == 'existence' else 'OLS'
    score_name = 'McFadden pseudo-$R^2$' if TASK == 'existence' else '$R^2$'
    table = table.copy()
    table['p_value_dyadic_normal'] = 2*stats.norm.sf(np.abs(table.coefficient/table.dyadic_se))
    table.to_csv(folder/'coefficients.csv', index=False)
    coeff = table.set_index('term')
    intercept = float(coeff.loc['intercept', 'coefficient'])
    x = np.linspace(0, 1, 201)
    predictions = {}
    for key in ORDER:
        # Morphological raw correlation [-1, 1] is displayed as (r+1)/2.
        raw = 2*x-1 if key == 'morphology' else x
        predictions[key] = intercept + coeff.loc[key, 'coefficient'] * (
            raw-scaling.loc[key, 'mean'])/scaling.loc[key, 'sd_ddof0']
    if TASK == 'existence':
        predictions = {key: expit(value) for key, value in predictions.items()}
    pd.DataFrame({'display_x': x, **predictions}).to_csv(folder/'conditional_prediction_lines.csv', index=False)
    style = {'font.family': 'DejaVu Sans', 'font.size': 25.2, 'axes.titlesize': 34.8,
             'axes.labelsize': 30.0, 'xtick.labelsize': 25.2, 'ytick.labelsize': 25.2, 'axes.linewidth': 2.2, 'xtick.major.width': 2, 'ytick.major.width': 2,
             'legend.fontsize': 24.0, 'svg.fonttype': 'none', 'pdf.fonttype': 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(20, 19))
        grid = fig.add_gridspec(2, 1, height_ratios=[12, 1], left=.11, right=.96,
                               top=.88, bottom=.19, hspace=.44)
        ax = fig.add_subplot(grid[0])
        bar = fig.add_subplot(grid[1])
        fig.suptitle(model_name + ': conditional predictions and contributions', fontsize=39.6, y=.97)
        fig.text(.11, .91, 'Each dimension varies from 0 to 1; other dimensions held at their means.', fontsize=24.0)
        for key in ORDER:
            ax.plot(x, predictions[key], color=COLORS[key], lw=3.5, label=LABELS[key])
        values = np.concatenate(list(predictions.values()))
        low, high = values.min(), values.max()
        span = max(high-low, .1)
        ax.set(xlim=(0, 1), ylim=(low-.08*span, high+.52*span),
               xlabel='Similarity / spatial closeness (0–1)',
               ylabel='Predicted probability of C > 0' if TASK == 'existence' else 'Predicted ln(C), C > 0')
        if TASK == 'existence':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(length=7, width=2.2)
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.legend(loc='upper right', frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(False)
        inset = ax.inset_axes([.08, .70, .58, .25])
        # Same coefficients and dyadic intervals as the original coefficient plot.
        yy = np.arange(4)[::-1]
        for y, key in zip(yy, ORDER):
            row = coeff.loc[key]
            inset.errorbar(row.coefficient, y,
                           xerr=[[row.coefficient-row.ci95_low], [row.ci95_high-row.coefficient]],
                           fmt='o', color=COLORS[key], lw=2.5, capsize=5, markersize=7)
            p_value = row.p_value_dyadic_normal
            p_text = f'{p_value:.2e}' if p_value < .001 else f'{p_value:.3f}'
            symbol = {'transcriptome': 'T', 'spatial': 'S', 'ontology': 'O', 'morphology': 'M'}[key]
            inset.annotate(f'$\\beta_{{{symbol}}}$ = {row.coefficient:.3f}, p = {p_text}',
                           (row.coefficient, y), xytext=(0, 12),
                           textcoords='offset points', ha='center', va='bottom',
                           fontsize=19.2, color=COLORS[key])
        inset.axvline(0, color='#888888', ls='--', lw=1)
        inset.set_yticks(yy, [r'$\beta_{T}$', r'$\beta_{S}$', r'$\beta_{O}$', r'$\beta_{M}$'], fontsize=27.6)
        inset.set_ylim(-.55, 3.9)
        inset.set_xlim(coeff.loc[ORDER, 'ci95_low'].min() - .045*(coeff.loc[ORDER, 'ci95_high'].max()-coeff.loc[ORDER, 'ci95_low'].min()),
                       coeff.loc[ORDER, 'ci95_high'].max() + .045*(coeff.loc[ORDER, 'ci95_high'].max()-coeff.loc[ORDER, 'ci95_low'].min()))
        inset.set_title('Standardized coefficients · 95% CI', fontsize=25.2, pad=12)
        inset.set_xlabel('Effect per +1 SD: log-odds' if TASK == 'existence' else 'Effect per +1 SD: ln(C)', fontsize=21.6)
        inset.tick_params(axis='x', labelsize=20.4, width=2, length=5)
        inset.spines[['top', 'right']].set_visible(False)
        inset.set_facecolor('white')
        total = float(decomposition.full_score.iloc[0])
        d = decomposition.set_index('component')
        keys = ORDER+['shared']
        parts = d.loc[keys, 'value'].to_numpy()
        if np.all(parts >= 0) and total > 0:
            position = 0.
            for key, value in zip(keys, parts):
                fraction = value/total
                bar.barh(0, fraction, left=position, height=.44,
                         color=COLORS[key], edgecolor='white', linewidth=1)
                if fraction >= .08:
                    bar.text(position+fraction/2, 0, f'{fraction:.1%}', ha='center', va='center', fontsize=21.6)
                position += fraction
            bar.set(xlim=(0, 1), ylim=(-.4, .4), yticks=[])
            bar.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            positive, negative = 0., 0.
            for key, value in zip(keys, parts):
                start = positive if value >= 0 else negative
                bar.barh(0, value, left=start, height=.44, color=COLORS[key], edgecolor='white')
                if value >= 0: positive += value
                else: negative += value
            bar.axvline(0, color='#555555', lw=1)
            bar.set(ylim=(-.4, .4), yticks=[])
        bar.set_title(f'Unique and shared contributions   |   Full-model {score_name} = {total:.4f}',
                      fontsize=25.2, pad=12, loc='left')
        bar.set_xticks([])
        bar.spines[['left', 'right', 'top', 'bottom']].set_visible(False)
        handles = [Patch(facecolor=COLORS[k],
                         label=(LABELS[k]+' unique' if k in LABELS else 'Shared contribution')
                         + f' ({d.loc[k, "fraction_of_full_score"]:.2%})') for k in keys]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.535, .16),
                   ncol=3, frameon=False, fontsize=20.4, columnspacing=1.8)
        fig.text(.11, .035,
                 'Morphological x = (raw correlation + 1)/2. Inset p values: two-sided dyadic normal tests.\n'
                 'Bar percentages refer to the full-model fit score. Shared contribution does not imply interaction.',
                 fontsize=18.0, linespacing=1.6)
        save_figure(fig, folder, model_name.lower()+'_coefficients_and_contributions',
                    'preview_'+model_name.lower()+'.png')


def plot_overall_comparison(data, features, folder):
    """Both standalone scripts reproduce this comparison on their original input data."""
    x = sm.add_constant(data[[f+'_z' for f in features]], has_constant='add')
    logit = sm.GLM(data.A, x, family=sm.families.Binomial()).fit()
    if not logit.converged:
        raise RuntimeError('Comparison logistic fit did not converge')
    positive = data.A == 1
    ols = sm.OLS(np.log(data.loc[positive, 'W']), x.loc[positive]).fit()
    values = [float(1-logit.llf/logit.llnull), float(ols.rsquared)]
    pd.DataFrame({'model': ['Logistic', 'OLS'],
                  'response': ['C > 0', 'ln(C), C > 0'],
                  'metric': ['McFadden pseudo-R2', 'OLS R2'], 'value': values,
                  'n_pairs': [len(data), int(positive.sum())],
                  'evaluation': ['in sample', 'in sample']}).to_csv(folder/'overall_model_fit_comparison.csv', index=False)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 16,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(11, 7))
        fig.subplots_adjust(left=.12, right=.96, bottom=.29, top=.86)
        ax.bar([0, 1], values, width=.52, color=['#549D80', '#609CD0'])
        ax.set(xticks=[0, 1], xticklabels=['Logistic\nMcFadden pseudo-$R^2$', 'OLS\n$R^2$ on ln(C), C > 0'],
               ylabel='Model-specific fit score', ylim=(0, max(values)*1.3),
               title='Overall model fit (in sample)')
        for i, (v, n) in enumerate(zip(values, [len(data), int(positive.sum())])):
            ax.text(i, v+max(values)*.03, f'{v:.4f}\nN = {n:,}', ha='center', va='bottom')
        ax.spines[['top', 'right']].set_visible(False)
        fig.text(.12, .075,
                 'Different outcomes and R-squared definitions; bar heights do not rank model quality.\n'
                 'Logistic: likelihood improvement. OLS: fraction of log-strength variance explained.',
                 fontsize=12, linespacing=1.6)
        save_figure(fig, folder, 'overall_model_fit_comparison', 'preview_overall_model_fit_comparison.png')


def main():
    # Configure input and output paths here.
    ROOT = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA')
    OUT = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/ols_results/5')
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
    decomposition = fit_score_decomposition(model_data, features, TASK, OUT)
    expected = metrics['logit_McFadden_R2'] if TASK == 'existence' else metrics['ols_R2']
    np.testing.assert_allclose(decomposition.full_score.iloc[0], expected, atol=1e-12)
    plot_model_results(OUT, table, summary, metrics, decomposition, scaling)
    plot_overall_comparison(data, features, OUT)
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
