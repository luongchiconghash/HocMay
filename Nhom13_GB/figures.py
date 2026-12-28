"""Vẽ lại hình báo cáo từ các tệp kết quả có sẵn."""
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
from analyse import stored
x,y,a,v,t=load()
teal,navy,rust,blue='#00816e','#17374f','#c4512a','#517dba'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':navy,
    'text.color':navy,'axes.labelcolor':navy,'font.size':10,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
def read(n):return pd.read_csv(RES/(n+'.csv'))
def start(n=2,h=3.6,rows=1):
    global fig
    fig,ax=plt.subplots(rows,n,figsize=(10,h),layout='constrained')
    return ax
def finish(n):
    fig.savefig(FIG/f'{n:02}.png',dpi=165,bbox_inches='tight')
    plt.close(fig)
names=dict(zip(x.columns,['Tuổi','Nghề nghiệp','Thâm niên','Thu nhập','Điểm tín dụng','Lịch sử tín dụng','Tiết kiệm','Dư nợ','Từng vỡ nợ','Số lần trễ hạn','Ghi chú xấu','Sản phẩm','Mục đích vay','Khoản vay','Lãi suất','DTI','LTI','PTI']))
ax=start(2,5,2)
for b,c in zip(ax.flat,['credit_score','debt_to_income_ratio','annual_income','credit_history_years']):
    b.hist([x.loc[y==i,c] for i in [0,1]],bins=28,stacked=True,color=[rust,teal],label=['Từ chối','Duyệt'])
    b.set(xlabel=names[c],ylabel='Số hồ sơ')
ax[0,0].legend()
finish(1)
b,c=start(h=4.1)
corr=read('stats').set_index('Unnamed: 0')['corr'].sort_values()
b.barh(corr.rename(index=names).index,corr,color=np.where(corr<0,rust,teal));b.set_xlabel('Tương quan Pearson với nhãn')
sub=x.sample(450,random_state=42)
c.scatter(sub.loan_to_income_ratio,sub.payment_to_income_ratio,s=9,c=navy,alpha=.6)
c.set(xlabel='LTI',ylabel='PTI',title='Hai tỷ số gần phụ thuộc tuyến tính')
finish(2)
b,c=start()
b.plot(np.loadtxt(RES/'loss.txt'),color=teal);b.set(xlabel='Vòng cập nhật',ylabel='Mất mát có điều chuẩn',title='Logistic tự cài bằng NumPy')
for k,col in zip(['LR','LR-plus','GB-base','GB'],[rust,blue,navy,teal]):
    f,r,_=roc_curve(y.loc[t],stored('Test',k))
    c.plot(f,r,label=k,color=col)
c.set(xlabel='Tỷ lệ dương giả',ylabel='Tỷ lệ dương thật',title='ROC trên Test');c.legend()
finish(3)
test=read('metrics').query("split=='Test' and model!='Majority'").sort_values('Acc')
b,c=start(h=4.2)
b.barh(test.model,test.Acc*100,color=np.where(test.model=='GB',teal,navy))
b.set(xlim=(84,94),xlabel='Accuracy (%) • trục bắt đầu ở 84%')
c.barh(test.model,test.FP,color=rust,label='FP')
c.barh(test.model,test.FN,left=test.FP,color=blue,label='FN')
c.set_xlabel('Số hồ sơ dự đoán sai');c.legend()
finish(4)
b,c=start()
b.plot([0,1],[0,1],'--',c=navy,label='Lý tưởng')
for k,col in zip(['GB','GB-base','LR-plus'],[teal,rust,blue]):
    frac,mean=calibration_curve(y.loc[t],stored('Test',k),n_bins=12)
    b.plot(mean,frac,'.-',c=col,label=k)
b.set(xlabel='Xác suất dự đoán trung bình',ylabel='Tỷ lệ duyệt quan sát');b.legend()
df=read('threshold').query("split=='Val' and t>=.35")
c.plot(df.t,df.cost,color=navy,label='5 FP + FN')
c.plot(df.t,df.FP,color=rust,label='FP');c.plot(df.t,df.FN,color=teal,label='FN')
c.axvline(.77,ls='--',c=blue,label='0,77')
c.set(xlabel='Ngưỡng trên Validation',ylabel='Số lỗi hoặc điểm phạt');c.legend()
finish(5)
for i,k in enumerate(['GB','LR-plus']):
    b,c=start(h=5)
    df=read('importance_'+k).query("feature!='loan_to_income_ratio+payment_to_income_ratio'").set_index('feature').sort_values('PI').rename(index=names)
    b.barh(df.index,df.PI,xerr=df.sd,color=teal)
    b.set_xlabel('PI • mức giảm ROC-AUC ± 1 độ lệch chuẩn')
    c.barh(df.index,df.SHAP,color=navy)
    c.set_xlabel('Trung bình trị tuyệt đối SHAP • log-odds')
    finish(6+i)
for i,(col1,col2) in enumerate([('credit_score','debt_to_income_ratio'),('credit_history_years','delinquencies_last_2yrs')]):
    ax=start(h=3.7)
    for b,col in zip(ax,[col1,col2]):
        df=read('pdp').query('variable==@col')
        curves=np.load(RES/('ice_'+col+'.npy'))
        b.plot(df.x,curves[:,:35],color=blue,alpha=.19,lw=1)
        b.plot(df.x,df.GB,color=teal,lw=3,label='PDP • GB')
        b.plot(df.x,df.LR,color=rust,lw=2,ls='--',label='PDP • LR-plus')
        b.set(xlabel=names[col],ylabel='Xác suất duyệt',ylim=(-.03,1.03));b.legend(loc='best')
    finish(8+i)
b,c=start()
df=read('pdp2').pivot(index='dti',columns='score',values='p')
im=b.pcolormesh(df.columns,df.index,df.values,cmap='viridis',vmin=0,vmax=1,shading='nearest')
fig.colorbar(im,ax=b,label='PDP • xác suất');b.set(xlabel='Điểm tín dụng',ylabel='DTI')
for d in [.15,.35,.55]:
    c.plot(df.columns,df.loc[d],label=f'DTI = {d:.2f}')
c.legend();c.set(xlabel='Điểm tín dụng',ylabel='Xác suất trung bình')
finish(10)
phi=pd.read_csv(RES/'shap_GB.csv',index_col=0)
ax=start()
for b,col in zip(ax,['credit_score','debt_to_income_ratio']):
    b.scatter(x.loc[t,col],phi[col],alpha=.17,s=5,c=teal)
    b.axhline(0,c=navy,lw=1);b.set(xlabel=names[col],ylabel='SHAP của GB • log-odds')
finish(11)
cases=['CUST126834','CUST143012','CUST133839','CUST109265','CUST115083']
p=stored('Test','GB')
for i,ids in enumerate([cases[:2],cases[2:4]]):
    ax=start(h=3.6)
    for b,id in zip(ax,ids):
        r=phi.loc[id].sort_values(key=abs,ascending=False)
        top=r.iloc[:6].rename(index=names).copy()
        top['12 biến khác']=r.iloc[6:].sum()
        top=top[::-1]
        b.barh(top.index,top,color=np.where(top>0,teal,rust))
        b.set(title=f'{id}  •  p = {p[id]:.4f}  •  y = {y[id]}',xlabel='Đóng góp vào log-odds')
    finish(12+i)
b,c=start()
gr=read('groups').query("by=='age'")
for k,style,color,l in [('base','o-',teal,'0,50'),('cost','s-',rust,'0,77'),('blind','^--',navy,'Ẩn tuổi và nghề'),('parity','D:',blue,'Ngưỡng theo tuổi')]:
    sub=gr.query('scenario==@k')
    b.plot(sub.group,sub.rate,style,c=color,label=l)
    c.plot(sub.group,sub.TPR,style,c=color,label=l)
b.set(xlabel='Nhóm tuổi',ylabel='Tỷ lệ dự đoán duyệt',ylim=(.2,1.01));b.legend(fontsize=9)
c.set(xlabel='Nhóm tuổi',ylabel='TPR',ylim=(.55,1.01))
finish(14)
for id in cases:
    print(id,p[id],y[id],phi.loc[id].nlargest(1).to_dict(),phi.loc[id].nsmallest(1).to_dict())
print(df.loc[[.15,.55],[550,750]])

