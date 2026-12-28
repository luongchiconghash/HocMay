"""Đo mức phụ thuộc AUC và kiểm tra cộng tính SHAP cho mọi hồ sơ Test."""
from core import *
from scipy.stats import spearmanr
from scipy.special import expit
import shap,itertools,math
def shapley3():
    # Một trò chơi nhỏ. Khi chưa biết biến, dùng trung bình trên 8 tổ hợp.
    def f(a,b,c):return 2*a+b-c+4*a*b
    def value(s):
        return np.mean([f(*r) for r in itertools.product([0,1],repeat=3) if all(r[i] for i in s)])
    phi=np.zeros(3)
    for order in itertools.permutations(range(3)):
        for j,i in enumerate(order):
            phi[i]+=(value(order[:j+1])-value(order[:j]))/6
    lib=shap.Explainer(lambda z: f(*z.T),np.array(list(itertools.product([0.,1.],repeat=3))),algorithm='exact')(np.ones((1,3)))
    assert np.allclose(lib.values[0],phi) and np.isclose(value([])+phi.sum(),value([0,1,2]))
    return dict(base=value([]),phi=phi.tolist(),score=f(1,1,1))
def explain():
    x,y,a,v,t=load()
    d=x.loc[t]
    stats={'toy':shapley3()}
    for k in ['GB','LR-plus']:
        m=joblib.load(RES/(k+'.joblib'))
        X=features(d,k)
        z=m[0].transform(X)
        columns=m[0].get_feature_names_out()
        def original(s):
            s=s.split('__',1)[1]
            return next((c for c in CATS if s.startswith(c+'_')),s)
        names=[original(c) for c in columns]
        if k=='GB':
            exp=shap.TreeExplainer(m[-1],feature_perturbation='tree_path_dependent',model_output='raw')
            phi=exp.shap_values(z)
            base=float(np.ravel(exp.expected_value)[0])
        else:
            mean=m[0].transform(features(x.loc[a],k)).mean(axis=0)
            phi=(z-mean)*m[-1].coef_[0]
            base=float(m[-1].intercept_[0]+mean@m[-1].coef_[0])
            table(dict(column=columns,beta=m[-1].coef_[0]),'coefficients')
        grouped=pd.DataFrame({c:phi[:,np.array(names)==c].sum(axis=1) for c in X},index=t)
        grouped.to_csv(RES/('shap_'+k+'.csv'),index_label='customer_id')
        score=m.decision_function(X)
        err=np.abs(grouped.sum(axis=1)-score+base).max()
        assert err<1e-6
        print(k,base,err,flush=True)
        auc=roc_auc_score(y.loc[t],score)
        rows=[]
        for group in [[c] for c in X]+([['loan_to_income_ratio',PTI]] if k=='GB' else []):
            rng=np.random.default_rng(42)
            changes=[]
            for _ in range(8):
                shuffled=X.copy()
                shuffled[group]=X[group].iloc[rng.permutation(len(t))].to_numpy()
                changes.append(auc-roc_auc_score(y.loc[t],m.decision_function(shuffled)))
            rows.append(dict(feature='+'.join(group),PI=np.mean(changes),sd=np.std(changes,ddof=1),
                       SHAP=grouped[group].sum(axis=1).abs().mean()))
        table(rows,'importance_'+k)
        rank=pd.DataFrame(rows[:X.shape[1]])
        stats[k]=dict(base=base,err=err,rho=spearmanr(rank.PI,rank.SHAP).statistic,
                overlap=list(sorted(set(rank.nlargest(5,'PI').feature)&set(rank.nlargest(5,'SHAP').feature))))
        print(k,stats[k],flush=True)
    save(stats,'xai')
    # Cùng 800 hồ sơ Test dùng cho các đường ICE, PDP và lưới hai chiều.
    sample=d.sample(800,random_state=42)
    m=joblib.load(RES/'GB.joblib')
    lr=joblib.load(RES/'LR-plus.joblib')
    grids={'credit_score':np.arange(450,851,20),'debt_to_income_ratio':np.round(np.arange(.05,.751,.035),3),
           'credit_history_years':np.arange(0,21),'delinquencies_last_2yrs':np.arange(0,6)}
    curves=[]
    for col,grid in grids.items():
        ice=[]
        for val in grid:
            tmp=sample.assign(**{col:val})
            p=m.predict_proba(tmp)[:,1]
            ice.append(p)
            curves.append(dict(variable=col,x=val,GB=p.mean(),LR=lr.predict_proba(features(tmp,'LR-plus'))[:,1].mean(),
                             q10=np.quantile(p,.10),q90=np.quantile(p,.90)))
        np.save(RES/('ice_'+col+'.npy'),np.array(ice))
    table(curves,'pdp')
    table([dict(score=s,dti=tau,p=m.predict_proba(sample.assign(credit_score=s,debt_to_income_ratio=tau))[:,1].mean())
        for s in range(450,851,25) for tau in np.round(np.arange(.05,.751,.05),2)],'pdp2')
if __name__=='__main__':explain()

