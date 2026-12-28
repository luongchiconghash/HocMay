"""Cố định phân hoạch, thay seed lấy mẫu cây. Chỉ so độ nhạy trên Validation."""
from core import *
from concurrent.futures import ProcessPoolExecutor
def check(seed):
    x,y,a,v,t=load()
    k='GB-d3' if seed==42 else 'GB'
    m=model(k,x)
    m[-1].set_params(random_state=seed)
    m.fit(x.loc[a],y.loc[a])
    return dict(model=k,seed=seed,**metrics(y.loc[v],m.predict_proba(x.loc[v])[:,1]))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        table(list(pool.map(check,[0,1,2,3,4,42])),'stability')

