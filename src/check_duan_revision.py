"""Re-fit only Table 6's G20_V0_iso probabilities and log-L2 severity.
Run from repository root. Writes aggregate diagnostics only. No parquet dependency.
"""
import os
for var in ('OMP_NUM_THREADS','LOKY_MAX_CPU_COUNT','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import jtaer_r2_revision_experiments as r
from data import build_factorial_features, compute_group_weights

MODEL='TP_F20i_G1_L2Smear_Unw'
OUT=r.RESULTS_ROOT/'duan_revision'

def init():
    global df, types, splits, manifest
    df=r.load_panel_data()
    types=r.classify_types(df).to_numpy()
    splits=r.build_shared_split_map(len(df),r.SEEDS,r.STEPS,{s:r.build_target(df,12+s) for s in r.STEPS})
    manifest=pd.read_csv(r.REPO_ROOT/'data/splits/seed_target_month_splits.csv').set_index(['seed','step'])

def run(pair):
    seed,step=pair
    tr,te=splits[pair]
    cell=manifest.loc[pair]
    assert r.index_hash(tr)==cell.train_index_hash and r.index_hash(te)==cell.test_index_hash
    t=r.INITIAL_WINDOW+step
    x=build_factorial_features(df,t,'V0')[0]
    assert np.array_equal(x,r._as_float32(r.build_raw_features(df,t)))
    y=r.build_target(df,t)
    amt=r.build_regression_target(df,t)
    fit,val=r.rolling_split(len(tr),np.random.RandomState(seed*1000+step),train_ratio=.8,stratify_labels=y[tr])
    w=compute_group_weights(types[tr],y[tr])
    a,b=tr[fit],tr[val]
    clf=r.train_lgbm_classifier(x[a],y[a],w[fit],x[b],y[b],use_focal=True,seed=seed,focal_gamma=2.0)
    cal=r.fit_probability_calibrators(clf.predict(x[b]),y[b])
    p=r.apply_probability_calibration(clf.predict(x[te]),'iso',cal)
    a,b=a[y[a]>0],b[y[b]>0]
    l2=r.train_lgbm_amount_custom(x[a],amt[a],None,seed=seed,objective='l2',target_transform='log1p')
    def predict(idx):
        return np.clip(l2['model'].booster_.predict(x[idx]),0,l2['log_upper'])
    residual=np.log1p(amt[b])-predict(b)
    factor=float(np.mean(np.exp(np.clip(residual,-10.,10.))))
    f=predict(te)
    old=p*np.maximum(np.expm1(f)*factor,0.)
    new=p*r.smear_log1p(f,factor)
    np.testing.assert_allclose(new-old,p*(factor-1.),atol=1e-5,rtol=1e-6)
    rows=[]
    for tag,score in [('original',old),('corrected',new)]:
        rows.append(dict(version=tag,model=MODEL,seed=seed,step=step,
            **r.eval_score_metrics(score,p,y[te],amt[te],types[te],te),scale_factor=factor))
    audit=dict(seed=seed,step=step,month=r.MONTH_COLS[t],n=len(te),n_val=len(b),
               clipped_residuals=int((np.abs(residual)>10).sum()),max_abs_score_shift=np.abs(new-old).max())
    mask=(types[te]=='A')
    for label,score in [('original',old),('corrected',new)]:
        audit['diagnostic_score_aw_auc_'+label]=r.compute_aw_auc(y[te][mask],score[mask],amt[te][mask])
    for k in [5,10]:
        left,right=[r.monitoring_topk_indices(u,te,k/100.) for u in [old,new]]
        audit[f'entries_at_{k}']=len(np.setdiff1d(left,right))
    for v in [100000,65320]:
        audit[f'changed_at_{v}']=int(((old>=v)!=(new>=v)).sum())
    print(seed,step,'S',round(factor,6),'ratio',rows[0]['amount_ratio'],rows[1]['amount_ratio'],flush=True)
    return rows,audit

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    pairs=[(seed,s) for seed in r.SEEDS for s in r.STEPS]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        result=list(pool.map(run,pairs))
    detail=pd.DataFrame([x for rows,_ in result for x in rows])
    diagnostics=pd.DataFrame([a for _,a in result])
    OUT.mkdir(exist_ok=True,parents=True)
    detail.to_csv(OUT/'paired_cells.csv',index=False)
    diagnostics.to_csv(OUT/'queue_changes.csv',index=False)
    before,after=[detail[(detail.version==v)&(detail.step>0)].mean(numeric_only=True) for v in ('original','corrected')]
    pd.DataFrame(dict(original=before,corrected=after,delta=after-before)).drop(['step','seed']).to_csv(OUT/'table6_comparison.csv',index_label='metric')
    print('Compared all 39 splits. Table 6 uses steps 1-12 only.')

if __name__=='__main__':
    main()
