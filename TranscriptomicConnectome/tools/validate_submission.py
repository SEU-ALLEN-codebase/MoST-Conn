"""Independent matrix-level audit; does not run or modify analysis entry points."""
from pathlib import Path
import argparse, ast, platform, importlib.metadata
import numpy as np,pandas as pd,json
from scipy.stats import spearmanr,pearsonr
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=None)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
r=root/'results'; report={}
def read(group,name):return pd.read_csv(r/group/'matrix'/name,index_col=0)
for n in (185,109):
 c=read('connectivity',f'connectivity_bilateral_sum_filtered_1_{n}x{n}.csv'); labels=c.index
 g=read('transcriptomic',f'brain_region_correlation_1_{n}x{n}.csv').loc[labels,labels]
 off=~np.eye(n,dtype=bool); cv=c.to_numpy(); gv=g.to_numpy(); pos=off&(cv>0)
 mu=cv.mean(); sd=cv.std(); threshold=mu+3*sd
 masks={'all':off,'connected':pos,'not_connected':off&(cv==0),'marginal':pos&(cv<=mu),'salient':off&(cv>mu)&(cv<=threshold),'strong':off&(cv>threshold)}
 result={'counts':{k:int(m.sum()) for k,m in masks.items()},'mean':mu,'sd':sd,'strong_threshold':threshold,'gene_means':{k:float(gv[m].mean()) for k,m in masks.items()},'spearman_all':float(spearmanr(cv[off],gv[off]).statistic),'spearman_connected':float(spearmanr(cv[pos],gv[pos]).statistic),'pearson_logC_gene':float(pearsonr(np.log(cv[pos]),gv[pos]).statistic),'gene_high_threshold':float(gv[off].mean()+gv[off].std())}
 edges=np.quantile(cv[pos],[.25,.5,.75]); qs=np.searchsorted(edges,cv[pos],side='left');result['quartiles']=[{'n':int((qs==i).sum()),'rho':float(spearmanr(cv[pos][qs==i],gv[pos][qs==i]).statistic)} for i in range(4)]
 d=read('spatial',f'spatial_distance_full_regions_{n}x{n}.csv').loc[labels,labels].to_numpy(); s=read('spatial',f'spatial_closeness_full_regions_{n}x{n}_inverse_normalized_diagonalmax.csv').loc[labels,labels].to_numpy()
 o=read('ontological',f'topological_similarity_{n}x{n}_normalized_diagonalmax.csv').loc[labels,labels].to_numpy(); raw=read('ontological',f'topological_similarity_{n}x{n}.csv').loc[labels,labels].to_numpy()
 result['ontology_raw_values']=np.unique(raw).tolist();result['ontology_normalized_values']=np.unique(o).tolist()
 if n==185:
  sn=(d.max()-d)/(d.max()-d.min());np.fill_diagonal(sn,1); result['spatial_normalization_max_error']=float(abs(sn-s).max())
  on=(raw-raw.min())/(raw.max()-raw.min());np.fill_diagonal(on,1);result['ontology_normalization_max_error']=float(abs(on-o).max())
 if n==109:
  m=read('morphological','region_pearson_corr_zscore_109x109.csv').loc[labels,labels].to_numpy();attrs=[gv,s,o,m]; a=np.column_stack([x[off] for x in attrs]);y=(cv[off]>0).astype(int)
  result['auc']={k:float(roc_auc_score(y,x[off])) for k,x in zip(['T','S','O','M'],attrs)}
  result['pearson_lnC']={k:float(pearsonr(x[pos],np.log(cv[pos])).statistic) for k,x in zip(['T','S','O','M'],attrs)}
  for key,mask in [('all',off),('connected',pos)]: result['spearman5_'+key]=spearmanr(np.column_stack([x[mask] for x in [cv]+attrs])).statistic.tolist()
  x=sm.add_constant((a-a.mean(axis=0))/a.std(axis=0));logit=sm.GLM(y,x,family=sm.families.Binomial()).fit();ols=sm.OLS(np.log(cv[pos]),x[y==1]).fit()
  result['logistic_beta']=logit.params.tolist();result['ols_beta']=ols.params.tolist();result['logistic_pseudoR2']=float(1-logit.llf/logit.llnull);result['ols_R2']=float(ols.rsquared)
 report[str(n)]=result
# Confirm manuscript counts and rounded numerical statements.
assert report['185']['counts'] == dict(all=34040, connected=16989, not_connected=17051,
                                     marginal=13151, salient=3538, strong=300)
assert report['109']['counts']['all'] == 11772
assert report['109']['counts']['connected'] == 6328
np.testing.assert_allclose([report['185']['spearman_all'],report['185']['spearman_connected'],
                           report['185']['pearson_logC_gene']], [.173,.415,.400], atol=.0005, rtol=0)
np.testing.assert_allclose(list(report['109']['pearson_lnC'].values()),
                           [.449,.466,.361,.336], atol=.0005, rtol=0)
np.testing.assert_allclose(report['109']['ols_beta'][1:], [.700,.976,.059,.363], atol=.0005, rtol=0)

# Every supplied matrix is finite, square and labeled consistently.
inventory=[]
for path in sorted(r.rglob('*.csv')):
    frame=pd.read_csv(path,index_col=0)
    assert frame.index.is_unique and frame.columns.is_unique
    assert frame.shape[0]==frame.shape[1] and set(frame.index)==set(frame.columns)
    assert np.isfinite(frame.to_numpy(dtype=float)).all()
    inventory.append({'file':path.relative_to(root).as_posix(),'shape':list(frame.shape)})

# Verify 109-region matrices are subsets rather than renormalized versions.
subset_errors={}
for small in sorted(r.rglob('*109x109*.csv')):
    large=small.with_name(small.name.replace('109x109','185x185'))
    if large.exists():
        a=pd.read_csv(small,index_col=0);b=pd.read_csv(large,index_col=0).loc[a.index,a.columns]
        error=float(np.max(np.abs(a.to_numpy()-b.to_numpy())))
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
        subset_errors[small.relative_to(root).as_posix()]=error

# Execute the original nested CV solver and split function unchanged, without
# executing main(), reading legacy paths or rendering figures.
from scipy.special import expit
from threadpoolctl import threadpool_limits
threadpool_limits(1)
syntax=ast.parse((root/'scripts/multidimensional/logistic_multidimensional.py').read_text(encoding='utf-8-sig'))
main_node=next(node for node in syntax.body if isinstance(node,ast.FunctionDef) and node.name=='main')
functions=[node for node in main_node.body if isinstance(node,ast.FunctionDef) and node.name in ('fit','node_splits')]
scope={'np':np,'expit':expit}
exec(compile(ast.Module(body=functions,type_ignores=[]),'<original CV functions>','exec'),scope)
i,j=np.where(off)
data=pd.DataFrame(np.column_stack([x[off] for x in attrs]),columns=['T','S','O','M'])
data['i']=i;data['j']=j;data['W']=cv[off]
features=['T','S','O','M'];cv_report={}
for task in ('existence','strength'):
    d=data.copy() if task=='existence' else data.loc[data.W>0].reset_index(drop=True)
    response=(d.W>0).to_numpy(float) if task=='existence' else np.log(d.W.to_numpy())
    variants={'intercept':[],**{k:[k] for k in features},'joint':features}
    repeats=[]
    for seed in (20261010,20261011,20261012):
        predictions={key:np.full(len(d),np.nan) for key in variants}
        for train,test in scope['node_splits'](d,5,seed):
            tr,te=d.loc[train],d.loc[test]
            assert not set(te.i)&set(np.r_[tr.i,tr.j])
            mean,sd=tr[features].mean(),tr[features].std(ddof=0)
            train_x=np.column_stack([np.ones(len(tr)),(tr[features]-mean)/sd])
            test_x=np.column_stack([np.ones(len(te)),(te[features]-mean)/sd])
            for key,selected in variants.items():
                keep=[0]+[features.index(k)+1 for k in selected]
                beta=scope['fit'](train_x[:,keep],response[train],np.zeros((len(keep),len(keep))),0.,task)
                predictions[key][test]=test_x[:,keep]@beta
        scores={key:float(roc_auc_score(response,expit(pred))) if task=='existence'
                else float(np.corrcoef(response,pred)[0,1]) for key,pred in predictions.items()}
        assert all(np.isfinite(pred).all() for pred in predictions.values())
        repeats.append({'seed':seed,**scores})
    cv_report[task]={'repetitions':repeats,'mean':{k:float(np.mean([row[k] for row in repeats])) for k in variants}}
np.testing.assert_allclose([cv_report['strength']['mean'][k] for k in features+['joint']],
                           [.439,.456,.343,.321,.544],atol=.0005,rtol=0)
np.testing.assert_allclose(cv_report['existence']['mean']['joint'],.517,atol=.0005,rtol=0)
report['cross_validation']=cv_report
report['inventory']=inventory
report['subset_max_errors']=subset_errors
report['environment']={'python':platform.python_version(),**{p:importlib.metadata.version(p)
                       for p in ['numpy','pandas','scipy','statsmodels','scikit-learn','threadpoolctl']}}
report['scope']='Matrix-level audit and original CV functions; no raw-data, atlas, bootstrap or full figure-pipeline rerun. 109-region strength-category thresholds above are diagnostic only; Fig. 5 uses the 185-region threshold.'
text=json.dumps(report,indent=2)
if args.output:
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(text+'\n',encoding='utf-8')
print('PASS: matrix integrity, subsets, manuscript counts/correlations/models and 3 x 5-fold CV.')
print(json.dumps(cv_report,indent=2))
