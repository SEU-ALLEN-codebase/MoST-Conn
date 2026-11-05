"""Within/between logistic fit. Run with Python, numpy, pandas, matplotlib.
Structure bootstrap resamples whole structures; node bootstrap resamples nodes
within structures, preserves both directions and recomputes group G means.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import ast, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Scale every figure text element, including explicit labels and annotations.
FONT_SCALE = 2.1
AXIS_LINEWIDTH = 2.8

def font_size(base):
    return base * FONT_SCALE

def sigmoid(z): return np.exp(-np.logaddexp(0,-z))
def fit(X,y,w):
    take=w>0; X=X[take]; y=y[take]; w=w[take]
    if np.linalg.matrix_rank(X)<3 or len(np.unique(y))<2: raise ValueError('unidentified')
    b=np.zeros(3)
    for _ in range(100):
        p=sigmoid(X@b); h=X.T@((w*np.maximum(p*(1-p),1e-12))[:,None]*X)
        step=np.linalg.solve(h,X.T@(w*(y-p)))
        loss=np.sum(w*(np.logaddexp(0,X@b)-y*(X@b))); rate=1.
        while rate>1e-8:
            bn=b+rate*step; z=X@bn
            if np.sum(w*(np.logaddexp(0,z)-y*z))<=loss+1e-10: break
            rate*=.5
        b=bn
        if np.max(abs(rate*step))<1e-8:
            if np.max(abs(b))>100 or np.linalg.cond(h)>1e12: raise ValueError('separation')
            return b
    raise ValueError('not converged')

def main():
    # Edit complete paths here; no command-line parser or project root is needed.
    correlation_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json')
    OUT = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_results/13')
    figure_dpi = 600

    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261005); audit={}; mats={}
    for key,path in [('G',correlation_path),('C',connectivity_path)]:
        f=pd.read_csv(path,index_col=0)
        assert f.index.is_unique and f.columns.is_unique and set(f.index)==set(f.columns)
        if mats: assert set(f.index)==set(labels)
        else: labels=f.index.tolist()
        a=f.loc[labels,labels].to_numpy(float); assert np.isfinite(a).all()
        mats[key]=a; audit[key]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'shape':list(a.shape),'symmetric':bool(np.allclose(a,a.T))}
    assert np.allclose(mats['G'],mats['G'].T) and (mats['C']>=0).all()
    cfg=ast.parse(anatomy_config_path.read_text(encoding='utf-8-sig'))
    cats=next(ast.literal_eval(n.value) for n in cfg.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BSTRUCTS13' for t in n.targets))
    tree={t['acronym']:t for t in json.loads(anatomy_tree_path.read_text(encoding='utf-8-sig'))}
    groups=[]
    for label in labels:
        matches=[cats[k] for k in tree[label]['structure_id_path'] if k in cats]
        assert len(matches)==1,(label,matches)
        groups.append(matches[0])
    groups=np.array(groups); pd.DataFrame({'region':labels,'structure':groups}).to_csv(OUT/'region_mapping.csv',index=False)
    i,j=np.where((groups[:,None]==groups[None,:]) & ~np.eye(len(labels),dtype=bool))
    d=pd.DataFrame({'region_i':np.array(labels)[i],'region_j':np.array(labels)[j],'structure':groups[i],'G':mats['G'][i,j],'C':mats['C'][i,j]})
    d['Y']=(d.C>0).astype(int); d['G_between']=d.groupby('structure').G.transform('mean'); d['G_within']=d.G-d.G_between
    assert np.allclose(d.G,d.G_between+d.G_within) and np.allclose(d.groupby('structure').G_within.mean(),0)
    codes,levels=pd.factorize(d.structure); K=len(levels); g=d.G.to_numpy(); y=d.Y.to_numpy(); ones=np.ones(len(d))
    def design(w):
        den=np.bincount(codes,weights=w,minlength=K)
        means=np.divide(np.bincount(codes,weights=w*g,minlength=K),den,out=np.zeros(K),where=den>0)
        gb=means[codes]
        return np.column_stack([ones,(g-gb)/.1,(gb-.8)/.1])
    X=design(ones); b=fit(X,y,ones); p=sigmoid(X@b)
    assert np.max(abs(X.T@(y-p)))<1e-5
    d['predicted_probability']=p; d.to_csv(OUT/'pair_predictions.csv',index=False)
    summary=d.groupby('structure',sort=False).agg(n_pairs=('Y','size'),n_positive=('Y','sum'),mean_G=('G','mean'),observed_probability=('Y','mean'),predicted_probability=('predicted_probability','mean')).reindex(list(cats.values()))
    summary['n_regions']=[int(sum(groups==k)) for k in summary.index]; summary.to_csv(OUT/'structure_summary.csv')
    print(summary.to_string(),flush=True)
    draws={}; results=[]; node_sets=[np.where(groups==k)[0] for k in levels]
    # Keep the original node-then-structure RNG order to reproduce the published intervals.
    for scheme in ['node','structure']:
        bs=[]
        for rep in range(2000):
            if scheme=='node':
                counts=np.zeros(len(labels))
                for nodes in node_sets: counts+=np.bincount(rng.choice(nodes,len(nodes),replace=True),minlength=len(labels))
                w=counts[i]*counts[j]
            else: w=np.bincount(rng.integers(K,size=K),minlength=K)[codes]
            try: bs.append(fit(design(w),y,w))
            except (ValueError,np.linalg.LinAlgError): bs.append(np.full(3,np.nan))
        bs=np.array(bs); draws[scheme]=bs; np.save(OUT/f'bootstrap_{scheme}.npy',bs)
        for t,name in [(1,'within'),(2,'between')]:
            vals=bs[:,t]; vals=vals[np.isfinite(vals)]; lo,hi=np.quantile(vals,[.025,.975])
            results.append(dict(uncertainty=scheme,term=name,beta_raw=b[t]/.1,beta_per_0_1=b[t],odds_ratio_per_0_1=np.exp(b[t]),ci_beta_per_0_1_low=lo,ci_beta_per_0_1_high=hi,ci_OR_low=np.exp(lo),ci_OR_high=np.exp(hi),valid_bootstrap=len(vals),requested_bootstrap=2000))
        print(scheme,'bootstrap complete',flush=True)
    res=pd.DataFrame(results); res.to_csv(OUT/'coefficients.csv',index=False)
    los=[]
    for k,name in enumerate(levels):
        w=(codes!=k).astype(float); z=fit(design(w),y,w)
        los.append({'omitted':name,'within_per_0_1':z[1],'between_per_0_1':z[2]})
    pd.DataFrame(los).to_csv(OUT/'leave_one_structure_out.csv',index=False)
    raw=[float(b[0]-8*b[2]),float(10*b[1]),float(10*b[2])]
    audit.update(n_regions=len(labels),n_pairs=len(d),n_positive=int(y.sum()),n_structures=K,raw_coefficients=raw,scaled_coefficients=b.tolist(),seed=20261005,bootstrap=2000,score_max=float(np.max(abs(X.T@(y-p)))),brier_in_sample=float(np.mean((y-p)**2)),pair_definition='within structure, directed, no diagonal',excluded_cross_structure=int(np.sum(groups[:,None]!=groups[None,:])))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    make_figures(OUT, 'logistic', dpi=figure_dpi)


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
            rtext=(f'$R^2 = {mf:.4f}$'+'\n'+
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
            title='OLS coefficients; uncertainty from 13 structures'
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
            lefttitle='Unequal contributions to pair-level OLS'
            heading='Positive connectivity strength: ln(C)'
        else:
            src=out
            counts=pd.read_csv(src/'structure_summary.csv').set_index('structure').n_pairs.sort_index()
            loo=pd.read_csv(src/'leave_one_structure_out.csv').set_index('omitted').reindex(counts.index)
            delta=(loo.within_per_0_1-loo.between_per_0_1)*10
            a=json.loads((src/'audit.json').read_text()); full=a['raw_coefficients'][1]-a['raw_coefficients'][2]
            xlabel='Directed pair count\n(zero and positive connectivity)'
            lefttitle='Unequal contributions to\npair-level Logistic model'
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
