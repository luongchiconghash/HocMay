"""Giao diện Python để minh họa trực tiếp dự đoán và SHAP. Chạy streamlit run app.py."""
from core import *
from analyse import stored,groups
import streamlit as st
import shap
import matplotlib.pyplot as plt
st.set_page_config(page_title='Nhóm 13 • Phê duyệt khoản vay',layout='wide')
@st.cache_resource
def setup():
    x,y,a,v,t=load()
    gb,lr=[joblib.load(RES/(k+'.joblib')) for k in ('GB','LR-plus')]
    return x.loc[t],y.loc[t],gb,lr,shap.TreeExplainer(gb[-1]),stored('Test','GB')
x,y,gb,lr,exp,p=setup()
st.title('Dự đoán và giải thích phê duyệt khoản vay')
st.caption('Nhóm 13  •  Gradient Boosting 300 cây  •  Dữ liệu mô phỏng  •  Kết quả chỉ phục vụ học tập')
tau=st.sidebar.slider('Ngưỡng duyệt',.01,.99,.50,.01)
st.sidebar.write('Validation chọn 0,77 nếu mỗi FP bị phạt 5 điểm và mỗi FN bị phạt 1 điểm.')
examples=['CUST126834','CUST143012','CUST133839','CUST109265','CUST115083']
cid=st.sidebar.selectbox('Mã hồ sơ Test',examples+sorted(set(x.index)-set(examples)))
sample,overall,models,plots=st.tabs(['Hồ sơ và SHAP','Ngưỡng và công bằng','So sánh mô hình','Giải thích toàn cục'])
with sample:
    left,right=st.columns([1,2])
    d=x.loc[[cid]].copy()
    with left:
        st.subheader(cid)
        changed=st.checkbox('Thử thay dữ liệu',key=cid)
        if changed:
            for c in x.columns[:-3]:
                if c in CATS:
                    opts=list(gb[0].named_transformers_['cat'].categories_[CATS.index(c)])
                    d.loc[cid,c]=st.selectbox(c,opts,opts.index(d.at[cid,c]),key=cid+c)
                else:
                    typ=int if pd.api.types.is_integer_dtype(x[c]) else float
                    d.loc[cid,c]=st.number_input(c,value=typ(d.at[cid,c]),step=1 if typ==int else (.01 if c=='interest_rate' else .1),key=cid+c)
            if d.annual_income.iloc[0]<=0:
                st.error('Thu nhập phải dương.')
                st.stop()
            for c,n in zip(x.columns[-3:],[d.current_debt,d.loan_amount,d.loan_amount/3]):
                d[c]=(n/d.annual_income).round(3)
            st.write(d.iloc[0,-3:])
            if (d.select_dtypes('number')<0).any().any() or d.at[cid,'defaults_on_file']>1:
                st.error('Kiểm tra các trường số và cờ vỡ nợ 0 hoặc 1.')
                st.stop()
            if not 18<=d.at[cid,'age']<=70 or not 348<=d.at[cid,'credit_score']<=850:
                st.error('Tuổi từ 18 đến 70 và điểm tín dụng từ 348 đến 850.')
                st.stop()
            st.caption('Hồ sơ thử không có nhãn. Các giá trị ngoài miền quan sát có thể cho kết quả kém tin cậy.')
        else:st.dataframe(d.T.astype(str),height=640)
    with right:
        prob=gb.predict_proba(d)[0,1]
        l=lr.predict_proba(features(d,'LR-plus'))[0,1]
        for col,name,value in zip(st.columns(3),['GB','Dự đoán GB','LR-plus'],[f'{prob:.2%}','Duyệt' if prob>=tau else 'Từ chối',f'{l:.2%}']):
            col.metric(name,value)
        if not changed:st.write('Nhãn gốc',int(y[cid]),' • ',['TN','FP','FN','TP'][2*int(y[cid])+int(prob>=tau)])
        phi=exp.shap_values(gb[0].transform(d))[0]
        names=[s.split('__',1)[1] for s in gb[0].get_feature_names_out()]
        names=[next((c for c in CATS if s.startswith(c+'_')),s) for s in names]
        vals=pd.Series(phi,index=names).groupby(level=0).sum().sort_values(key=abs)
        base=float(np.ravel(exp.expected_value)[0])
        assert np.isclose(base+vals.sum(),gb.decision_function(d)[0])
        fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained')
        ax.barh(vals.index,vals,color=np.where(vals>0,'#00816e','#c4512a'))
        ax.axvline(0,color='#163447',lw=.8)
        ax.set_xlabel('Đóng góp SHAP vào log-odds')
        st.pyplot(fig);plt.close(fig)
        st.write(f'Nền {base:.5f} cộng 18 đóng góp ({vals.sum():+.5f}) cho {base+vals.sum():.5f} log-odds.')
with overall:
    r=metrics(y,p,tau)
    for col,k in zip(st.columns(4),['TN','FP','FN','TP']):col.metric(k,int(r[k]))
    st.write(f"Accuracy {r['Acc']:.2%} • Điểm phạt 5 trên 1 là {r['cost']}")
    for name,col in [('Tuổi',bands(x)),('Nghề',x.occupation_status)]:
        rows,s=groups(y,p>=tau,'GB',name,col)
        st.subheader(name)
        st.dataframe(pd.DataFrame(rows).drop(columns=['by','scenario']),hide_index=True)
        st.write(f"DIR {s['DIR']:.3f} • DPD {s['DPD']:.3f} • EOD {s['EOD']:.3f}")
with models:
    r=pd.read_csv(RES/'metrics.csv')
    mode=st.radio('Bảng kết quả',['Kết quả chính','Toàn bộ Test','CV trên Train'],horizontal=True)
    if mode=='CV trên Train':
        st.caption('Trung bình trên 3 phần phân tầng của Train')
        st.dataframe(r.query("split=='CV'").groupby('model')[['AUC','Acc','Macro']].mean().sort_values('AUC',ascending=False))
    else:
        results=r.query("split=='Test'").copy()
        if mode=='Kết quả chính':
            results=results[results.model.isin(['GB','HGB-FE','GB-base','LR','LR-plus'])]
        results['Tổng lỗi']=results.FP+results.FN
        st.caption('Ngưỡng cố định 0,50 cho xác suất. SVM dùng điểm quyết định tại 0.')
        st.dataframe(results[['model','AUC','Acc','Macro','FP','FN','Tổng lỗi']].sort_values('AUC',ascending=False),hide_index=True)
with plots:
    charts={'PI và SHAP của GB':6,'PDP và ICE':8,'Điểm tín dụng và DTI':10,'Chiều tác động SHAP':11}
    choice=st.radio('Biểu đồ',list(charts),horizontal=True)
    st.image(str(FIG/f'{charts[choice]:02}.png'))
