"""Đánh giá trên cùng chỉ mục. Ngưỡng và các phép hiệu chuẩn chỉ học trên Val."""
from core import *
from matrix import LogisticRegressionMatrixGD,verify_mlp_matrix_backprop
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from scipy.special import logit
from scipy.stats import binomtest,rankdata
def stored(s,k):
    return pd.read_csv(RES/(s+'_'+k+'.csv'),index_col=0,float_precision='round_trip').iloc[:,0]
def compare(y,p,b):
    y=np.asarray(y,dtype=bool)
    one=(np.array(p)>=.5)==y
    two=(np.array(b)>=.5)==y
    win=int((one&~two).sum());loss=int((two&~one).sum())
    rng=np.random.default_rng(2026)
    draws=[]
    for _ in range(1500):
        ids=rng.integers(len(y),size=len(y))
        mask=y[ids]
        da=(rankdata(p[ids])-rankdata(b[ids]))[mask].sum()/(mask.sum()*(~mask).sum())
        draws.append([one[ids].mean()-two[ids].mean(),da])
    return dict(win=win,loss=loss,p=binomtest(win,win+loss).pvalue,interval=np.percentile(draws,[2.5,97.5],axis=0).tolist())
def groups(y,s,tag,kind,group):
    rows=[]
    for g in sorted(group.unique()):
        sub=group==g
        z=y[sub];d=s[sub]
        rows.append(dict(scenario=tag,by=kind,group=g,n=len(z),actual=z.mean(),rate=d.mean(),
               TPR=d[z==1].mean(),FPR=d[z==0].mean(),pos=z.sum()))
    df=pd.DataFrame(rows)
    return rows,dict(scenario=tag,by=kind,DIR=df.rate.min()/df.rate.max(),DPD=df.rate.max()-df.rate.min(),
                     EOD=df.TPR.max()-df.TPR.min(),FPRgap=df.FPR.max()-df.FPR.min(),accuracy=(s==y).mean())
def run():
    x,y,a,v,t=load()
    p=stored('Test','GB');q=stored('Val','GB')
    assert np.array_equal(p.index,t) and np.array_equal(q.index,v)
    summary={}
    grid=[]
    for split,prob in [('Val',q),('Test',p)]:
        for cut in range(5,100):
            grid.append(dict(split=split,t=cut/100,**metrics(y.loc[prob.index],prob,cut/100)))
    table(grid,'threshold')
    val=pd.DataFrame(grid).query("split=='Val'")
    policies=[]
    for w in [1,3,5]:
        cut=val.loc[(val.FP*w+val.FN).idxmin(),'t']
        policies.append(dict(fp_fn_ratio=w,optimal_threshold=cut))
    summary['policy']=policies
    cuts=policies[-1]['optimal_threshold']
    iso=IsotonicRegression(out_of_bounds='clip').fit(q,y.loc[v])
    platt=LogisticRegression(C=1e5).fit(logit(q.values[:,None]),y.loc[v])
    table([dict(calibration=name,**metrics(y.loc[t],r)) for name,r in [
        ('raw',p),('sigmoid',platt.predict_proba(logit(p.values[:,None]))[:,1]),('isotonic',iso.predict(p))]],'calibration')
    bv=bands(x.loc[v]);bt=bands(x.loc[t])
    target=(q>=.5).mean()
    byage=q.groupby(bv).quantile(1-target)
    summary['group_threshold']=byage.to_dict()
    gr=[];gaps=[]
    for name,d in [('base',p>=.5),('cost',p>=cuts),('blind',stored('Test','GB-blind')>=.5),
                   ('parity',p>=bt.map(byage))]:
        for kind,cols in [('age',bt),('job',x.loc[t].occupation_status)]:
            r,s=groups(y.loc[t],d,name,kind,cols)
            gr.extend(r);gaps.append(s)
    table(gr,'groups');table(gaps,'gaps')
    z=features(x,'GB-blind')
    proxy=make_pipeline(preprocessing(z),HistGradientBoostingRegressor(random_state=42)).fit(z.loc[a],x.loc[a].age)
    summary['proxyR2']=proxy.score(z.loc[t],x.loc[t].age)
    high=x.loc[t].debt_to_income_ratio>.5
    summary['high']=dict(n=high.sum(),tp=(high&(p>=.5)&y.loc[t].eq(1)).sum(),fp=(high&(p>=.5)&y.loc[t].eq(0)).sum())
    num=x.select_dtypes('number')
    q1,q3=num.quantile(.25),num.quantile(.75)
    flag=(num<q1-1.5*(q3-q1))|(num>q3+1.5*(q3-q1))
    stats=num.describe().T
    stats['IQR_out']=flag.sum()
    stats['corr']=num.corrwith(y)
    stats['VIF']=np.diag(np.linalg.inv(num.loc[a].corr().values))
    stats.to_csv(RES/'stats.csv')
    young=x.age<=19
    suspect=x.credit_history_years>x.age-18
    summary['data']=dict(missing=x.isna().sum().sum(),duplicate=x.assign(y=y).duplicated().sum(),out=flag.any(axis=1).sum(),
            suspect=suspect.sum(),young=young.sum(),lost=(young&suspect).sum(),remaining=(young&~suspect).sum(),corr=x.loan_to_income_ratio.corr(x[PTI]))
    for c,n in zip(x.columns[-3:],[x.current_debt,x.loan_amount,x.loan_amount/3]):
        assert np.allclose((n/x.annual_income).round(3),x[c])
    lr=joblib.load(RES/'LR.joblib')
    A=lr[0].transform(x.loc[a]);B=lr[0].transform(x.loc[t])
    gd=LogisticRegressionMatrixGD().fit(A,y.loc[a])
    summary['matrix']=dict(initial=gd.loss_history[0],final=gd.loss_history[-1],grad=gd.check_gradient(A[:64],y.loc[a[:64]]),
          acc=(gd.predict(B)==y.loc[t]).mean(),mlp=verify_mlp_matrix_backprop(A[:64],y.loc[a[:64]]))
    np.savetxt(RES/'loss.txt',gd.loss_history)
    for k in ['LR','LR-plus','GB-base','HGB-FE','GB-early','GB-FE']:
        summary[k]=compare(y.loc[t],p.values,stored('Test',k).values)
    save(summary,'analysis')
    print(json.dumps(summary,indent=1,default=lambda x:x.item()))
if __name__=='__main__':run()

