"""Chạy từ thư mục dự án. Mỗi tiến trình tự đọc đúng tệp và chia theo seed 42."""
from core import *
from concurrent.futures import ProcessPoolExecutor
import sys
FINAL=['GB','GB-blind','GB-early','SVM','HGB-FE','LR','LR-plus','Majority','GB-base','GB-FE','GB-drop','HGB','MLP','RF']
CV=['GB','GB-FE','GB-drop','GB-200','GB-d3','GB-slow','GB-base','SVM','RF','MLP','LR','LR-plus','LR-drop',
    'LR-log','LR-both','LR-FE','Majority','PLA','Tree','ExtraTrees','Ada','HGB','HGB-FE']
def fit(task):
    k,i=task
    x,y,a,v,t=load()
    x=features(x,k)
    if i:
        u,w=list(StratifiedKFold(3,shuffle=True,random_state=42).split(x.loc[a],y.loc[a]))[i-1]
        test=[('CV',a[w])]
        a=a[u]
    else:test=[('Val',v),('Test',t)]
    m=model(k,x).fit(x.loc[a],y.loc[a])
    if not i and k in ('GB','LR','LR-plus','HGB-FE','GB-blind','GB-early'):
        joblib.dump(m,RES/(k+'.joblib'),compress=3)
    rows=[]
    for split,b in test:
        proba=hasattr(m,'predict_proba')
        s=m.predict_proba(x.loc[b])[:,1] if proba else m.decision_function(x.loc[b])
        if not i:pd.Series(s,index=b,name=k).to_csv(RES/(split+'_'+k+'.csv'))
        rows.append(dict(model=k,fold=i,split=split,dim=m[-1].n_features_in_,**metrics(y.loc[b],s,.5 if proba else 0,proba)))
    print(k,i,rows[-1]['Acc'],flush=True)
    return rows
if __name__=='__main__':
    tasks=[(k,0) for k in FINAL]+[(k,i) for k in CV for i in (1,2,3)]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        rows=[]
        for batch in pool.map(fit,tasks):
            rows.extend(batch)
            table(rows,'metrics')
    cv=pd.DataFrame(rows).query("split=='CV'")
    cv.groupby('model')[['Acc','Macro','AUC']].agg(['mean','std']).sort_values(('AUC','mean'),ascending=False).to_csv(RES/'cv.csv')

