"""Kiểm tra nhanh bản phát hành, không huấn luyện lại."""
from core import *
from analyse import stored
from scipy.special import expit
x,y,a,v,t=load()
assert [len(a),len(v),len(t)]==[35000,7500,7500] and len(set(a)|set(v)|set(t))==50000
r=pd.read_csv(RES/'metrics.csv')
assert len(r.query("split=='CV'"))==69
for split,ids in [('Test',t),('Val',v)]:
    for row in r[r.split==split].itertuples():
        s=stored(split,row.model)
        assert np.array_equal(s.index,ids)
        m=metrics(y.loc[ids],s,0 if row.model=='SVM' else .5,row.model!='SVM')
        for col,value in m.items():assert np.isclose(getattr(row,col),value)
for k in ('GB','LR-plus','LR','GB-blind','GB-early','HGB-FE'):
    m=joblib.load(RES/(k+'.joblib'))
    pred=m.predict_proba(features(x.loc[t],k))[:,1]
    assert np.allclose(pred,stored('Test',k),atol=1e-10,rtol=0)
    if k in ('GB','LR-plus'):
        phi=pd.read_csv(RES/('shap_'+k+'.csv'),index_col=0)
        base=json.loads((RES/'xai.json').read_text(encoding='utf8'))[k]['base']
        assert np.allclose(expit(base+phi.loc[t].sum(axis=1)),pred,atol=1e-9,rtol=0)
p=stored('Test','GB')
m=metrics(y.loc[t],p)
assert [m['TN'],m['FP'],m['FN'],m['TP']]==[3090,282,246,3882]
assert metrics(y.loc[t],p,.77)['cost']==1106
assert len(list(FIG.glob('*.png')))==14
print('OK • 69 lượt CV, 28 bảng điểm Val/Test, 6 pipeline và SHAP hai mô hình. GB',m)

