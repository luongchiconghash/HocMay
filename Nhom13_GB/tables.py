"""Đưa các số đo chưa làm tròn vào bảng LaTeX, định dạng khi xuất."""
from core import *
def frame(name):
    return pd.read_csv(RES/(name+'.csv'))
def write(file,caption,head,rows):
    widths='l'+'r'*(len(head)-1)
    def line(vals):
        return ' & '.join(str(s).replace('_',r'\_') for s in vals)+r' \\'
    lines=[r'\begin{table}[H]',r'\caption{'+caption+'}',r'\footnotesize\setstretch{1.03}\begin{tabular}{'+widths+'}',
           r'\toprule',line(head),r'\midrule',*[line(row) for row in rows],r'\bottomrule\end{tabular}\end{table}']
    (ROOT/'report'/(file+'.tex')).write_text('\n'.join(lines),encoding='utf8')
def f(z,n=4):return f'{z:.{n}f}'.replace('.',',')
def pct(z):return f(z*100,2)
r=frame('metrics')
cv=r.query("split=='CV'").groupby('model').agg(AUC=('AUC','mean'),Acc=('Acc','mean'),Macro=('Macro','mean'),sd=('AUC','std'),dim=('dim','first')).sort_values('AUC',ascending=False)
assert len(cv)==23
write('cv','Kiểm định chéo phân tầng trên Train, sắp theo ROC-AUC trung bình',
    ['Cấu hình','Số cột','Acc. (\\%)','F1 macro','AUC','ĐLC AUC'],
    [[k,int(d['dim']),pct(d.Acc),f(d.Macro),f(d.AUC,6),f(d.sd,6)] for k,d in cv.iterrows()])
test=r.query("split=='Test'").sort_values('AUC',ascending=False)
write('test','Kết quả trên cùng 7.500 hồ sơ Test tại ngưỡng mặc định',
      ['Cấu hình','Acc. (\\%)','AUC','F1 duyệt','F1 macro','FP','FN','Tổng lỗi'],
      [[d.model,pct(d.Acc),f(d.AUC,5),f(d.F1),f(d.Macro),d.FP,d.FN,d.FP+d.FN] for d in test.itertuples()])
write('groups','Phân nhóm trên Test với GB tại ngưỡng 0,50. Các tỷ lệ tính theo phần trăm',
      ['Nhóm','Số mẫu','Nhãn 1','Tỷ lệ nhãn 1','Dự đoán 1','TPR','FPR'],
      [[d.group,d.n,d.pos,pct(d.actual),pct(d.rate),pct(d.TPR),pct(d.FPR)] for d in frame('groups').query("scenario=='base'").itertuples()])
write('imp','Tác động toàn cục của 18 biến trong GB trên Test',
      ['Biến','PI','ĐLC của PI','TB trị tuyệt đối SHAP'],
      [[d.feature,f(d.PI,6),f(d.sd,6),f(d.SHAP)] for d in frame('importance_GB').iloc[:18].sort_values('PI',ascending=False).itertuples()])
write('stat','Thống kê 15 đặc trưng số. Cột cuối đếm các giá trị ngoài hàng rào IQR',
     ['Biến','Trung bình','ĐLC','Trung vị','Ngoài IQR'],
     [[d.iloc[0],f(d['mean'],3),f(d['std'],3),f(d['50%'],3),int(d['IQR_out'])] for _,d in frame('stats').iterrows()])
write('cost','Độ nhạy theo ngưỡng của GB. Điểm phạt quy ước một FP bằng năm FN',
      ['Tập','Ngưỡng','FP','FN','Lỗi','Phạt','Acc. (\\%)','Recall (\\%)'],
      [[d.split,f(d.t,2),d.FP,d.FN,d.FP+d.FN,d.cost,pct(d.Acc),pct(d.Recall)] for d in frame('threshold').query('t in [0.50,0.58,0.75,0.77,0.85]').itertuples()])
write('stab','Kết quả trên Validation khi thay seed của cây, giữ nguyên tập dữ liệu',
      ['Biến thể','Seed','Accuracy (\\%)','ROC-AUC','FP','FN'],
      [[d.model,d.seed,pct(d.Acc),f(d.AUC,6),d.FP,d.FN] for d in frame('stability').itertuples()])

