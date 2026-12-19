"""Kiểm tra bổ sung cho Tuần 9. Các phép thử giữ nguyên mô hình chính đã chọn."""
import json
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from workflow_final import (SEED, SUMMARY_PATH, MODELS_DIR, load_splits, load_raw_data,
                            make_candidates, engineer_features, sigmoid)
from run_xai_fairness import aggregate_encoded_to_23

def audit():
    df, X, y = load_raw_data()
    train, val, test = load_splits()
    assert X.shape == (50000,18) and df.customer_id.is_unique and not df.isna().any().any()
    assert set.union(*(set(s.X.index) for s in (train,val,test))) == set(X.index)
    params = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))["grid_search_hgb"]["best_params"]
    candidates = make_candidates(X.columns)
    h = clone(candidates["hgb_fe"]).set_params(**params).fit(train.X,train.y)
    lr = candidates["baseline"].fit(train.X,train.y)
    p = h.predict_proba(test.X)[:,1]
    v = h.predict_proba(val.X)[:,1]
    err_lr = lr.predict(test.X) != test.y
    err_h = (p >= .5) != test.y
    result = dict(auc=float(roc_auc_score(test.y,p)),lr_auc=float(roc_auc_score(test.y,lr.predict_proba(test.X)[:,1])),
                  fixed=int((err_lr & ~err_h).sum()),introduced=int((err_h & ~err_lr).sum()),
                  shared=int((err_h & err_lr).sum()))
    # Bỏ lãi suất và PTI trước khi cấp giá. Tắt toàn bộ FE ở cả hai nhánh để so sánh cùng điều kiện.
    raw={}
    for key, cols in [('full',list(X)),('reduced',[c for c in X if c not in ('interest_rate','payment_to_income_ratio')])]:
        model = make_candidates(cols)['hgb_raw'].set_params(**params).fit(train.X[cols],train.y)
        raw[key]=float(roc_auc_score(val.y, model.predict_proba(val.X[cols])[:,1]))
    result['raw_val_auc']=raw
    # Kiểm tra xem điểm tốt nhất của lưới ban đầu có nằm sát biên.
    costs={}
    for threshold in np.arange(1,100)/100:
        tn,fp,fn,tp=confusion_matrix(val.y,v>=threshold).ravel()
        costs[f'{threshold:.2f}']=int(5*fp+fn)
    result['fine_val_min']={k:c for k,c in costs.items() if c==min(costs.values())}
    result['by_threshold']={}
    for t in [.50,.85]:
        a = pd.DataFrame({'y':test.y,'pred':p>=t,'age':pd.cut(test.X.age,[17,25,35,50,100]),'job':test.X.occupation_status})
        metrics={}
        for col in ['age','job']:
            rows=[]
            for g,d in a.groupby(col,observed=True):
                tn,fp,fn,tp=confusion_matrix(d.y,d.pred).ravel()
                rows.append(dict(group=str(g),n=len(d),approved=float(d.pred.mean()),tpr=float(tp/(tp+fn)),fpr=float(fp/(fp+tn)),fp=int(fp),fn=int(fn)))
            rates=[r['approved'] for r in rows]
            metrics[col]=dict(dir=min(rates)/max(rates), eod=float(np.ptp([r['tpr'] for r in rows])),rows=rows)
        result['by_threshold'][str(t)]=metrics
    # PI sau FE và PI qua toàn bộ pipeline, cùng hoán vị và mẫu.
    for label, model, data in [('frozen',h[1:],engineer_features(val.X)),('recomputed',h,val.X)]:
        pi=permutation_importance(model,data,val.y,n_repeats=10,scoring='roc_auc',random_state=SEED,n_jobs=1)
        result[label]={c:float(s) for c,s in zip(data.columns,pi.importances_mean)}
    # Hai dòng Train có nhãn khác nhau. Chỉ lấy cột điểm tín dụng đã chuẩn hóa.
    i=[int(np.flatnonzero(train.y==k)[0]) for k in (1,0)]
    names=list(lr[0].get_feature_names_out())
    z=lr[0].transform(train.X.iloc[i])[:,names.index('num__credit_score')]
    B=np.column_stack((np.ones(2),z))
    w=np.zeros(2)
    r=sigmoid(B@w)-train.y.iloc[i].to_numpy()
    grad=B.T@r/2
    result['matrix']={'ids':df.loc[train.X.index[i],'customer_id'].tolist(),'X':B.tolist(),'grad':grad.tolist(),'w1':(w-.5*grad).tolist()}
    # TreeSHAP trên toàn bộ Test. Lưu đủ 23 cột, không chỉ các thanh lớn nhất.
    ft=engineer_features(test.X)
    prep=h.named_steps['prep']
    tree=shap.TreeExplainer(h.named_steps['clf'])
    sv=tree.shap_values(prep.transform(ft))
    grouped=aggregate_encoded_to_23(sv,prep.get_feature_names_out(),list(ft))
    base=float(np.asarray(tree.expected_value).item())
    diff=float(np.max(np.abs(sigmoid(base+grouped.sum(axis=1))-p)))
    assert diff<1e-8
    result['max_probability_error']=diff
    out=pd.DataFrame({'customer_id':df.loc[test.X.index,'customer_id'],'loan_status':test.y,
                      'p_hgb':p,'pred_050':(p>=.5).astype(int),'pred_085':(p>=.85).astype(int),'base_log_odds':base})
    out['top_feature']=ft.columns[np.abs(grouped).argmax(axis=1)]
    out=pd.concat([out,pd.DataFrame(grouped,index=out.index,columns=['shap_'+c for c in ft])],axis=1)
    out.to_csv(MODELS_DIR/'shap_test.csv',index=False, float_format='%.12g')
    (MODELS_DIR/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':
    with threadpool_limits(1):
        audit()
