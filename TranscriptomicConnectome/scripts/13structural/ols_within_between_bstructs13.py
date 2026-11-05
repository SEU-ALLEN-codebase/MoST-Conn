"""Reproducible positive-connectivity within-between decomposition.
Run: python ols_within_between_bstructs13.py
Outcome: natural logarithm ln(C), calculated using numpy.log.
Dependencies: numpy, pandas, scipy, matplotlib. No additional covariates.
The default matrices are directed: every off-diagonal cell is an observation.
"""
import ast, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FONT_SCALE = 2.1
AXIS_LINEWIDTH = 2.8

def font_size(base):
    return base * FONT_SCALE


def read_matrix(path):
    d = pd.read_csv(path, index_col=0)
    assert d.index.is_unique and d.columns.is_unique
    assert set(d.index) == set(d.columns)
    d = d.loc[d.index, d.index].astype(float)
    assert np.isfinite(d.to_numpy()).all(), 'Nonfinite input: specify missing-data policy first'
    return d

def main():
    # Configure complete paths and analysis settings directly here.
    gene_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    config_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py')
    tree_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json')
    out = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/ols_results/13')
    bootstrap = 20000
    seed = 20261002
    figure_dpi = 600
    source_paths = dict(gene=gene_path, connectivity=connectivity_path,
                        config=config_path, tree=tree_path)
    out.mkdir(parents=True, exist_ok=True)
    g, c = read_matrix(gene_path), read_matrix(connectivity_path)
    assert set(g.index) == set(c.index)
    c = c.loc[g.index, g.index]
    cfg = ast.parse(Path(config_path).read_text(encoding='utf-8-sig'))
    cats = next(ast.literal_eval(n.value) for n in cfg.body if isinstance(n, ast.Assign)
                and any(isinstance(v, ast.Name) and v.id == 'BSTRUCTS13' for v in n.targets))
    tree = json.loads(Path(tree_path).read_text(encoding='utf-8-sig'))
    anatomy = {v['acronym']: v for v in tree}
    mapping = []
    for r in g.index:
        path = anatomy.get(r, {}).get('structure_id_path', [])
        group = next((cats[k] for k in reversed(path) if k in cats), None)
        assert group is not None, f'Unmapped region: {r}'
        mapping.append({'region':r, 'structure':group, 'structure_id_path':str(path)})
    mapping = pd.DataFrame(mapping); mapping.to_csv(out/'region_mapping.csv', index=False)
    labels = g.index.to_numpy(); groups = mapping.structure.to_numpy()
    off = ~np.eye(len(g), dtype=bool); same = groups[:,None] == groups[None,:]
    eligible = off & same; keep = eligible & (c.to_numpy() > 0)
    i,j = np.where(keep)
    d = pd.DataFrame(dict(region_i=labels[i], region_j=labels[j], structure=groups[i],
                          gene_similarity=g.to_numpy()[i,j], connectivity=c.to_numpy()[i,j]))
    d['G_between'] = d.groupby('structure').gene_similarity.transform('mean')
    d['G_within'] = d.gene_similarity - d.G_between
    d['log_connectivity'] = np.log(d.connectivity)
    err = float(np.max(np.abs(d.gene_similarity-d.G_between-d.G_within)))
    assert np.allclose(d.gene_similarity, d.G_between+d.G_within, atol=1e-14, rtol=0)
    assert d.groupby('structure').G_within.mean().abs().max() < 1e-14
    assert (d.region_i != d.region_j).all() and (d.connectivity > 0).all()
    d.to_csv(out/'analysis_pairs.csv', index=False)
    summaries=[]
    for k in cats.values():
        sub=d[d.structure==k]; nr=int((groups==k).sum())
        row=dict(structure=k,region_count=nr,eligible_directed_pairs=nr*(nr-1),pair_count=len(sub),
                 unique_unordered_pairs=len({tuple(sorted(x)) for x in zip(sub.region_i,sub.region_j)}))
        for col in ['gene_similarity','connectivity','log_connectivity','G_within']:
            for stat in ['mean','std','median','min','max']:
                row[f'{col}_{stat}']=getattr(sub[col],stat)()
        summaries.append(row)
    s=pd.DataFrame(summaries); s.to_csv(out/'structure_statistics.csv',index=False)
    active=s[s.pair_count>0].copy(); keys=active.structure.tolist(); K=len(keys)
    X=np.column_stack([np.ones(len(d)),d.G_within,d.G_between]); y=d.log_connectivity.to_numpy()
    beta=np.linalg.lstsq(X,y,rcond=None)[0]; residual=y-X@beta
    # Independent algebra check: between slope equals count-weighted regression of structure means.
    Z=np.column_stack([np.ones(K),active.gene_similarity_mean]); w=active.pair_count.to_numpy()
    b_group=np.linalg.lstsq(Z*np.sqrt(w[:,None]),active.log_connectivity_mean*np.sqrt(w),rcond=None)[0]
    assert np.allclose(beta[[0,2]],b_group)
    assert np.allclose(beta[1], np.dot(d.G_within,y)/np.dot(d.G_within,d.G_within))
    # Cluster CR1 sandwich with t_(K-1), an approximate small-cluster interval.
    inv=np.linalg.inv(X.T@X); meat=np.zeros((3,3)); xx=[]; xy=[]
    for k in keys:
        m=d.structure.to_numpy()==k; score=X[m].T@residual[m]
        meat+=np.outer(score,score); xx.append(X[m].T@X[m]); xy.append(X[m].T@y[m])
    xx=np.array(xx); xy=np.array(xy)
    covariance=inv@meat@inv*(K/(K-1))*((len(d)-1)/(len(d)-3))
    se=np.sqrt(np.diag(covariance)); crit=t.ppf(.975,K-1)
    # Resample whole structures uniformly; all their observed pairs travel together.
    # Centers remain unchanged within each replicated whole structure.
    rng=np.random.default_rng(seed); boots=[]
    for _ in range(bootstrap):
        draw=rng.integers(K,size=K); A=xx[draw].sum(axis=0); B=xy[draw].sum(axis=0)
        if np.linalg.matrix_rank(A)==3: boots.append(np.linalg.solve(A,B))
    boots=np.array(boots); ci=np.quantile(boots,[.025,.975],axis=0)
    coef=pd.DataFrame(dict(term=['intercept','beta_W','beta_B'],estimate=beta,
        cluster_CR1_se=se,cluster_t95_low=beta-crit*se,cluster_t95_high=beta+crit*se,
        structure_bootstrap95_low=ci[0],structure_bootstrap95_high=ci[1]))
    coef.to_csv(out/'coefficients.csv',index=False)
    pd.DataFrame(boots,columns=['intercept','beta_W','beta_B']).to_csv(out/'structure_bootstrap.csv',index=False)
    loo=[]
    for k in keys:
        m=d.structure.to_numpy()!=k; b=np.linalg.lstsq(X[m],y[m],rcond=None)[0]
        loo.append(dict(omitted_structure=k,intercept=b[0],beta_W=b[1],beta_B=b[2]))
    loo=pd.DataFrame(loo); loo.to_csv(out/'leave_one_structure_out.csv',index=False)
    # Weighting sensitivity only: same between-mean relationship, equal structure weights.
    equal=np.linalg.lstsq(Z,active.log_connectivity_mean,rcond=None)[0]
    meta=dict(N=len(d),K=K,region_count=len(g),directed=True,
        gene_max_asymmetry=float(np.max(np.abs(g.to_numpy()-g.to_numpy().T))),
        connectivity_max_asymmetry=float(np.max(np.abs(c.to_numpy()-c.to_numpy().T))),
        diagonal_excluded=len(g),off_diagonal_count=int(off.sum()),within_structure_eligible=int(eligible.sum()),
        within_structure_nonpositive_excluded=int((eligible & ~(c.to_numpy()>0)).sum()),
        reconstruction_max_error=err,group_mean_centering_max_error=float(d.groupby('structure').G_within.mean().abs().max()),
        bootstrap_requested=bootstrap,bootstrap_valid=len(boots),seed=seed,
        bootstrap_fraction_W_positive=float((boots[:,1]>0).mean()),
        bootstrap_fraction_B_negative=float((boots[:,2]<0).mean()),
        bootstrap_fraction_joint_pattern=float(((boots[:,1]>0)&(boots[:,2]<0)).mean()),
        equal_structure_weight_between_slope=float(equal[1]),
        pair_weight_effective_structure_count=float(w.sum()**2/(w@w)),
        r_squared=float(1-np.sum(residual**2)/np.sum((y-y.mean())**2)),
        sources={name:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for name,path in source_paths.items()},
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    (out/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    make_figures(out, 'ols', dpi=figure_dpi)
    print(f'Outputs: {out.resolve()}')


def cluster_tests(pairs, model):
    """Approximate CR1 cluster-Wald tests, two-sided t with K-1 df.

    Whole-structure percentile bootstrap intervals are reported separately.
    The independent sampling units are structures, not directed pairs.
    """
    from scipy.stats import t
    X = np.column_stack([np.ones(len(pairs)), pairs.G_within, pairs.G_between])
    if model == 'logistic':
        p = pairs.predicted_probability.to_numpy()
        residual = pairs.Y.to_numpy() - p
        bread = np.linalg.inv(X.T @ ((p * (1-p))[:, None] * X))
    else:
        y = pairs.log_connectivity.to_numpy()
        residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        bread = np.linalg.inv(X.T @ X)
    groups = pairs.structure.to_numpy()
    levels = np.unique(groups)
    K, N = len(levels), len(pairs)
    scores = np.array([X[groups == k].T @ residual[groups == k] for k in levels])
    covariance = bread @ (scores.T @ scores) @ bread * (K/(K-1)) * ((N-1)/(N-3))
    return covariance, K-1

def make_figures(out, model, dpi=600):
    import json
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':font_size(16),'axes.linewidth':AXIS_LINEWIDTH,'xtick.major.width':AXIS_LINEWIDTH,'ytick.major.width':AXIS_LINEWIDTH,'svg.fonttype':'none','mathtext.fontset':'dejavusans','legend.frameon':False,'legend.markerscale':2})
    if True:
        if model=='logistic':
            import json
            src=out
            a=json.loads((src/'audit.json').read_text())
            w,b=a['raw_coefficients'][1:]
            boot=np.load(src/'bootstrap_structure.npy')
            bw,bb=boot[:,1]*10,boot[:,2]*10
            title='Logistic coefficients;\nuncertainty from 13 structures'
            from sklearn.metrics import roc_auc_score
            pairs=pd.read_csv(src/'pair_predictions.csv')
            y=pairs.Y.to_numpy(); prob=pairs.predicted_probability.to_numpy()
            efron=1-np.sum((y-prob)**2)/np.sum((y-y.mean())**2)
            auc=roc_auc_score(y,prob)
            ll=np.sum(y*np.log(prob)+(1-y)*np.log1p(-prob))
            null=np.sum(y*np.log(y.mean())+(1-y)*np.log1p(-y.mean()))
            mf=1-ll/null
            rtext=(f'McFadden $R^2 = {mf:.4f}$'+'\n'+
                   f'AUC = {auc:.4f}'+'\n'+
                   f'$N$={len(y)}')
            print('Efron',efron,'AUC',auc,'N',len(y))
            xlabel='coefficient strength'
        else:
            src=out
            c=pd.read_csv(src/'coefficients.csv').set_index('term')
            w,b=c.loc['beta_W','estimate'],c.loc['beta_B','estimate']
            boot=pd.read_csv(src/'structure_bootstrap.csv')
            bw,bb=boot.beta_W.to_numpy(),boot.beta_B.to_numpy()
            title='OLS coefficients;\nuncertainty from 13 structures'
            pairs=pd.read_csv(src/'analysis_pairs.csv')
            import json
            rsq=json.loads((src/'audit.json').read_text())['r_squared']
            rtext=f'$R^2 = {rsq:.4f}$'+'\n'+f'$N$={len(pairs)}'
            xlabel='coefficient strength'
        from scipy.stats import t
        covariance, test_df = cluster_tests(pairs, model)
        fig,ax=plt.subplots(figsize=(22,13))
        records=[]
        for y,term,est,draws in [(2,'Between',b,bb),(1,'Within',w,bw),(0,'Difference',w-b,bw-bb)]:
            draws = draws[np.isfinite(draws)]
            lo,hi=np.quantile(draws,[.025,.975])
            contrast = np.array([0., 0., 1.]) if term == 'Between' else np.array([0., 1., 0.]) if term == 'Within' else np.array([0., 1., -1.])
            se = np.sqrt(contrast @ covariance @ contrast)
            statistic = est / se
            p_value = float(2 * t.sf(abs(statistic), test_df))
            p_label = '$p < 0.001$' if p_value < .001 else f'$p = {p_value:.3f}$'
            ax.annotate(p_label, xy=(est,y), xytext=(0,-22),
                        textcoords='offset points', ha='center', va='top',
                        fontsize=font_size(17))
            highlight = '#b22222' if term == 'Difference' else '#2864a5'
            ax.hlines(y,lo,hi,color=highlight,lw=4,label='95% CI' if y==2 else None)
            ax.scatter(est,y,color=highlight if term == 'Difference' else 'black',s=160,zorder=4)
            ax.annotate(f'{est:.3f}', xy=(est,y), xytext=(0,16),
                        textcoords='offset points', ha='center', va='bottom',
                        fontsize=font_size(23), color=highlight if term == 'Difference' else 'black',
                        fontweight='bold' if term == 'Difference' else 'normal', zorder=5,
                        bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
            records.append(dict(term=term,estimate=est,low95=lo,high95=hi,cluster_CR1_se=se,t_statistic=statistic,df=test_df,p_value=p_value,test='Two-sided cluster CR1 t; H0: coefficient or difference = 0',ci_method='Whole-structure percentile bootstrap',valid_bootstrap=len(draws)))
        ax.axvline(0,color='#555555',ls='--',lw=4,zorder=0)
        ax.set_yticks([2,1,0],[r'Between: $\beta_B$',r'Within: $\beta_W$',r'Difference: $\beta_W-\beta_B$'])
        ax.set_ylim(-.65,3.25)
        ax.set_xlabel(xlabel,fontsize=font_size(23),labelpad=14)
        ax.set_title(title,fontsize=font_size(23),pad=15)
        ax.text(.02,.96,rtext,transform=ax.transAxes,va='top',fontsize=font_size(16))
        legend = ax.legend(loc='upper right',fontsize=font_size(17),frameon=False,markerscale=2)
        for handle in legend.legend_handles:
            if hasattr(handle, 'set_linewidth'): handle.set_linewidth(8)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',labelsize=font_size(17))
        ax.tick_params(axis='y',labelsize=font_size(20))
        fig.text(.5,.015,f'Two-sided cluster CR1 t tests (df = {test_df}); unadjusted p values',ha='center',fontsize=font_size(13))
        fig.tight_layout(rect=(0,.055,1,1))
        for ext in ['png','svg']:fig.savefig(out/f'{model}_coefficients_with_difference_metrics_labeled.{ext}',dpi=dpi)
        plt.close(fig)
        pd.DataFrame(records).to_csv(out/f'{model}_intervals_metrics.csv',index=False)
        print(model,records[-1])

    # Larger text for the sample-distribution and influence panels.
    def panel_font_size(base):
        return font_size(base) * 1.8

    plt.rcParams.update({'font.size':panel_font_size(11), 'axes.titlesize':panel_font_size(13.2), 'axes.labelsize':font_size(23), 'xtick.labelsize':panel_font_size(11), 'ytick.labelsize':panel_font_size(11),'axes.spines.top':False,'axes.spines.right':False})
    task=model
    if True:
        if task=='ols':
            src=out
            d=pd.read_csv(src/'analysis_pairs.csv'); counts=d.groupby('structure').size().sort_index()
            loo=pd.read_csv(src/'leave_one_structure_out.csv').set_index('omitted_structure').reindex(counts.index)
            delta=loo.beta_W-loo.beta_B
            c=pd.read_csv(src/'coefficients.csv').set_index('term'); full=c.loc['beta_W','estimate']-c.loc['beta_B','estimate']
            xlabel='Positive directed pair count'
            lefttitle='Unequal contributions to\npair-level OLS'
            heading='Positive connectivity strength: ln(C)'
        else:
            src=out
            counts=pd.read_csv(src/'structure_summary.csv').set_index('structure').n_pairs.sort_index()
            loo=pd.read_csv(src/'leave_one_structure_out.csv').set_index('omitted').reindex(counts.index)
            delta=(loo.within_per_0_1-loo.between_per_0_1)*10
            a=json.loads((src/'audit.json').read_text()); full=a['raw_coefficients'][1]-a['raw_coefficients'][2]
            xlabel='Directed pair count (zero and positive connectivity)'
            lefttitle='Unequal contributions to pair-level Logistic model'
            heading='Nonzero connectivity probability: P(C > 0)'
        lefttitle='Region pair distributions'
        xlabel='Pair count'
        structure_order = ['Isocortex','OLF','HPF','CTXsp','STR','PAL','TH','HY','MB','P','MY','CBX','CBN']
        counts = counts.reindex(structure_order)
        delta = delta.reindex(structure_order)
        assert counts.notna().all() and delta.notna().all()
        fig,axs=plt.subplots(1,2,figsize=(30,14),sharey=True,layout='constrained')
        fig.suptitle(heading,fontsize=panel_font_size(14))
        fig.get_layout_engine().set(h_pad=0.25, w_pad=0.12)
        axs[0].barh(counts.index,counts.values,color='#2864a5')
        for i,n in enumerate(counts):axs[0].text(n+counts.max()*.012,i,str(n),va='center',fontsize=panel_font_size(9))
        axs[0].set(xlabel=xlabel,title=lefttitle,xlim=(0,counts.max()*1.2))
        axs[0].invert_yaxis()
        axs[1].tick_params(axis='y',left=False,labelleft=False)
        axs[1].spines['left'].set_visible(False)
        positions = np.arange(len(counts))
        axs[1].scatter(delta,positions,color='#2864a5',s=140,linewidths=1.2,zorder=3)
        axs[1].axvline(0,color='#555555',ls='--',lw=4,zorder=1)
        axs[1].set(xlabel=r'Difference: $\beta_W - \beta_B$',title='Leave-one-structure-out influence')
        # Identical limits, tick positions and panel geometry in both scripts.
        axs[1].set_xlim(-5, 7)
        axs[1].set_xticks([-5, -3, -1, 0, 1, 3, 5, 7])
        axs[0].set_xlim(0, 1800)
        axs[0].set_xticks([0, 600, 1200, 1800])
        assert delta.between(-5, 7).all(), 'Expand common influence limits in BOTH scripts'
        assert counts.max() <= 1800, 'Expand common count limits in BOTH scripts'
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=.115, right=.985, bottom=.16, top=.83, wspace=.12)
        for panel in axs:
            panel.set_title(panel.get_title(), pad=28)
            panel.xaxis.labelpad = 16
        for ext in ['png','svg']:fig.savefig(out/f'{task}_sample_and_influence.{ext}',dpi=dpi)
        plt.close(fig)
        pd.DataFrame({'structure':counts.index,'pair_count':counts.values,'difference_after_omission':delta.values,'full_sample_difference':full}).to_csv(out/f'{task}_influence_values.csv',index=False)
        print(task, 'N=',counts.sum(),'full difference=',full)


if __name__=='__main__':
    main()
