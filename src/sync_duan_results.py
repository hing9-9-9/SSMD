"""Audit and optionally refresh the two 03b CSVs and stage_3 of the master JSON.

Use --apply on copies of the 686c0b2 artifacts after running check_duan_revision.py.
With no arguments, verify the corrected outputs without writing anything.
"""
import argparse
import json
import numpy as np
import pandas as pd
from check_duan_revision import MODEL, OUT, r

folder=r.OUT_DIR
detail_path=folder/'03b_severity_alternatives_detail.csv'
summary_path=folder/'03b_severity_alternatives.csv'
master_path=folder/'r2_master_summary.json'
def read(path):
    return pd.read_csv(path,float_precision='round_trip')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    apply=parser.parse_args().apply
    detail=read(detail_path)
    summary=read(summary_path)
    master=json.loads(master_path.read_text())
    pair=read(OUT/'paired_cells.csv')
    diag=read(OUT/'queue_changes.csv').set_index(['seed','step'])
    old,new=[pair[pair.version==v].set_index(['seed','step']) for v in ('original','corrected')]
    assert len(old)==len(new)==len(diag)==39 and old.index.is_unique and new.index.is_unique
    assert len(new.loc[new.index.get_level_values(1)>0])==36
    assert diag[['entries_at_5','entries_at_10','changed_at_100000','changed_at_65320']].eq(0).all().all()
    df=r.load_panel_data()
    typ=r.classify_types(df).to_numpy()
    yy={s:r.build_target(df,12+s) for s in r.STEPS}
    sp=r.build_shared_split_map(len(df),r.SEEDS,r.STEPS,yy)
    history=df[r.MONTH_COLS].fillna(0).to_numpy()
    assert len(detail[detail.model==MODEL])==39
    for i,row in detail.iterrows():
        key=(int(row.seed),int(row.step))
        if row.model==MODEL:
            ref=old.loc[key] if apply else new.loc[key]
            for col in ref.index:
                if col in ('model','version'): continue
                expected=ref[col]
                if apply and col=='a_aw_auc':
                    expected=diag.loc[key,'diagnostic_score_aw_auc_original']
                np.testing.assert_allclose(row[col],expected,rtol=1e-10,atol=1e-10)
                detail.at[i,col]=new.loc[key,col]
        elif row.model.startswith('TP_F20i_G1_'):
            # All the 03b two-part fitted rows use exactly the same p_iso.
            for metric in ['auc','ap','ece_width','ece_mass']:
                np.testing.assert_allclose(row[metric],new.loc[key,metric],atol=1e-10,rtol=1e-10)
            detail.at[i,'a_aw_auc']=new.loc[key,'a_aw_auc']
        elif row.model=='HistMean':
            t=12+key[1]
            test=sp[key][1]
            p=(history[test,:t]>0).mean(axis=1)
            np.testing.assert_allclose(row.auc,r.roc_auc_score(yy[key[1]][test],p),atol=1e-10,rtol=1e-10)
            m=typ[test]=='A'
            detail.at[i,'a_aw_auc']=r.compute_aw_auc(yy[key[1]][test][m],p[m],history[test,t][m])
        if not apply:
            np.testing.assert_allclose(row.a_aw_auc,detail.at[i,'a_aw_auc'],atol=1e-10,rtol=1e-10)
    for i,row in summary.iterrows():
        rows=detail[detail.model==row.model]
        if row.window.startswith('common'): rows=rows[rows.step>0]
        avg=rows.mean(numeric_only=True)
        for c in avg.index:
            if not apply or (row.model!=MODEL and c!='a_aw_auc'):
                np.testing.assert_allclose(row[c],avg[c],atol=1e-10,rtol=1e-10,equal_nan=True)
            if row.model==MODEL or c=='a_aw_auc': summary.at[i,c]=avg[c]
    entry=next(x for x in master['stage_3']['common_12m_models'] if x['model']==MODEL)
    updated=summary[(summary.model==MODEL)&summary.window.str.startswith('common')].iloc[0]
    for k in entry:
        if k!='model':
            if not apply: np.testing.assert_allclose(entry[k],updated[k],rtol=1e-10,atol=1e-10)
            entry[k]=float(updated[k])
    fmt={'amount_ratio':(1,3),'mean_bias':(1,0),'mae':(1,0),'a_mae':(1,0),
         'queue_100k_frac':(100,2),'cap5_share':(100,2),'a_miss10_krw':(1e-6,1),
         'rule_val_krw':(1e-6,1),**{'ratio_'+x:(1,2) for x in 'ABCD'}}
    displayed={k:round(updated[k]*a,b) for k,(a,b) in fmt.items()}
    print('Table 6',displayed)
    prior=old[old.index.get_level_values(1)>0].mean(numeric_only=True)
    changes=[k for k,(a,b) in fmt.items() if round(prior[k]*a,b)!=displayed[k]]
    assert changes==['a_mae'] and displayed['a_mae']==2822104
    if apply:
        detail.to_csv(detail_path,index=False)
        summary.to_csv(summary_path,index=False)
        master_path.write_text(json.dumps(master,indent=2,ensure_ascii=False)+'\n')
    print('PASS. Checked all 39 paired cells, both summary windows and master JSON. Updated files:',apply)

if __name__=='__main__':
    main()
