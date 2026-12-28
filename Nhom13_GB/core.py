"""Quy trình thống nhất cho huấn luyện, đánh giá và diễn giải."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import hashlib, json, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression,Perceptron
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier,ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, confusion_matrix, f1_score, log_loss,
                             average_precision_score, brier_score_loss)
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
FIG=ROOT/'report/fig'
CSV=ROOT/'data/Loan_approval_data_2025.csv'
CATS=['occupation_status','product_type','loan_intent']
MONEY=['annual_income','savings_assets','current_debt','loan_amount']
PTI='payment_to_income_ratio'
GB=dict(n_estimators=300,max_depth=4,learning_rate=.1,subsample=.8,min_samples_leaf=60,random_state=42)
def load():
    assert hashlib.sha256(CSV.read_bytes()).hexdigest()=='1a71788f41d4b36a85a9b3f1f7f861971f5b30317ff4a22c2d99d34edf6e13d9'
    df=pd.read_csv(CSV).set_index('customer_id',verify_integrity=True)
    y=df.pop('loan_status')
    a,b=train_test_split(df.index.to_numpy(),test_size=.3,random_state=42,stratify=y)
    v,t=train_test_split(b,test_size=.5,random_state=42,stratify=y.loc[b])
    return df,y,np.asarray(a),np.asarray(v),np.asarray(t)
def features(x,kind):
    x=x.copy()
    if kind in ('LR-log','LR-plus','LR-both'):
        x[MONEY]=np.log1p(x[MONEY])
    if kind in ('LR-plus','LR-both','LR-drop','GB-drop'):
        x=x.drop(columns=PTI)
    if kind in ('GB-FE','HGB-FE','LR-FE'):
        x['burden']=(x.current_debt+x.loan_amount)/(x.annual_income+1)
        x['reserve']=x.savings_assets/(x.loan_amount+1)
        x['risk']=3*x.defaults_on_file+1.5*x.delinquencies_last_2yrs+x.derogatory_marks
        x['pressure']=x.debt_to_income_ratio*x.interest_rate
        x['stability']=x.years_employed/(x.age-18).clip(lower=1)
    if kind=='GB-blind':x=x.drop(columns=['age','occupation_status'])
    if kind=='GB-early':x=x.drop(columns='interest_rate')
    return x
def preprocessing(x,drop=False):
    cat=[c for c in CATS if c in x]
    return ColumnTransformer([('num',StandardScaler(),[c for c in x if c not in cat]),
         ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first' if drop else None),cat)])
def model(k,x):
    h=HistGradientBoostingClassifier(max_depth=8,max_iter=200,learning_rate=.08,l2_regularization=.5,random_state=42)
    alg={'Majority':DummyClassifier(strategy='most_frequent'),'PLA':Perceptron(random_state=42),
        'Tree':DecisionTreeClassifier(max_depth=8,random_state=42),'RF':RandomForestClassifier(n_estimators=120,random_state=42),
        'ExtraTrees':ExtraTreesClassifier(n_estimators=120,random_state=42),'Ada':AdaBoostClassifier(random_state=42),
        'SVM':SVC(C=100,gamma=.01,cache_size=500),'MLP':MLPClassifier(hidden_layer_sizes=(32,16),early_stopping=True,random_state=42),
        'HGB':h,'HGB-FE':h,'GB-base':GradientBoostingClassifier(random_state=42),
        'GB-200':GradientBoostingClassifier(**{**GB,'n_estimators':200}),
        'GB-d3':GradientBoostingClassifier(**{**GB,'max_depth':3}),
        'GB-slow':GradientBoostingClassifier(**{**GB,'learning_rate':.05})}
    if k.startswith('LR'):m=LogisticRegression(C=10. if k=='LR-plus' else 1.,max_iter=3000,random_state=42)
    elif k in alg:m=alg[k]
    elif k in ('GB','GB-FE','GB-drop','GB-blind','GB-early'):m=GradientBoostingClassifier(**GB)
    else:raise ValueError(k)
    return make_pipeline(preprocessing(x,k in ['HGB','HGB-FE']),m)
def metrics(y,p,t=.5,proba=True):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    r=dict(TN=tn,FP=fp,FN=fn,TP=tp,Acc=(tp+tn)/len(y),Precision=tp/max(tp+fp,1),Recall=tp/max(1,tp+fn),
          F1=f1_score(y,p>=t),Macro=f1_score(y,p>=t,average='macro'),AUC=roc_auc_score(y,p),
          AP=average_precision_score(y,p),cost=5*fp+fn)
    if proba:r.update(Brier=brier_score_loss(y,p),LogLoss=log_loss(y,p))
    return r
def bands(x):
    return pd.cut(x.age,[0,24,34,44,54,200],labels=['18-24','25-34','35-44','45-54','55+']).astype(str)
def save(obj,name):
    (RES/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf8')
def table(rows,name):
    pd.DataFrame(rows).to_csv(RES/(name+'.csv'),index=False,encoding='utf-8-sig')




