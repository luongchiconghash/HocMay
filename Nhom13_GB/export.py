"""Đóng gói bản demo tĩnh. Mọi tham số lấy từ các pipeline đã khớp."""
from core import *
import base64
from analyse import stored
def export():
    x,y,a,v,t=load()
    m=joblib.load(RES/'GB.joblib')
    lr=joblib.load(RES/'LR-plus.joblib')
    def counts(ids):return [len(ids),int(y.loc[ids].sum())]
    source=dict(matches=True,total=counts(x.index),dti=counts(x.index[x.debt_to_income_ratio>.5]),
        default=counts(x.index[x.defaults_on_file==1]),products={k:counts(g.index) for k,g in x.groupby('product_type')},
        intents={k:counts(g.index) for k,g in x.groupby('loan_intent')})
    d=x.loc[t].copy()
    cols=m[0].transformers_[0][2]+CATS
    d=d[cols].assign(id=t,y=y.loc[t],p=stored('Test','GB'),lr=stored('Test','LR-plus'))
    s=m[0].named_transformers_['num'];sl=lr[0].named_transformers_['num']
    cat=m[0].named_transformers_['cat']
    trees=[]
    for est in m[-1].estimators_.ravel():
        tree=est.tree_
        trees.append([[int(tree.feature[i]),tree.threshold[i],int(tree.children_left[i]),int(tree.children_right[i]),tree.weighted_n_node_samples[i]]
            if tree.children_left[i]!=-1 else [-1,float(tree.value[i,0,0])*m[-1].learning_rate,0,0,tree.weighted_n_node_samples[i]]
            for i in range(tree.node_count)])
    r=pd.read_csv(RES/'metrics.csv')
    cv=r.query("split=='CV'").groupby('model').agg(AUC=('AUC','mean'),Acc=('Acc','mean'),Macro=('Macro','mean'),sd=('AUC','std')).reset_index()
    assert len(cv)==23 and len(trees)==300
    data=dict(source=source,names=cols,rows=d.values.tolist(),trees=trees,base=float(m[-1]._raw_predict_init(m[0].transform(x.loc[t[:1]]))[0,0]),
        mean=s.mean_.tolist(),scale=s.scale_.tolist(),cats=[c.tolist() for c in cat.categories_],
        lm=sl.mean_.tolist(),ls=sl.scale_.tolist(),coef=lr[-1].coef_[0].tolist(),bias=float(lr[-1].intercept_[0]),
        cv=cv.to_dict('records'),test=r.query("split=='Test'")[['model','Acc','AUC','AP','Macro','FN','FP']].to_dict('records'),
        val=json.loads((RES/'analysis.json').read_text())['policy'])
    pics=['data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode() for f in sorted(FIG.glob('*.png'))]
    assert len(pics)==14
    js='const D='+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\nconst pics='+json.dumps(pics)+';\n'
    html=(ROOT/'web/template.html').read_text(encoding='utf-8-sig')
    (ROOT/'Demo_Nhom13.html').write_text(html.replace('/*INJECT*/',js+(ROOT/'web/engine.js').read_text(encoding='utf-8-sig')),encoding='utf8')
if __name__=='__main__':export()

