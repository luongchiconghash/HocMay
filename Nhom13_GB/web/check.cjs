// node web/check.cjs • đối chiếu trực tiếp với các tệp dự đoán và SHAP bằng Python
const fs=require('fs'),assert=require('assert');
const html=fs.readFileSync("Demo_Nhom13.html","utf8"),D=JSON.parse(html.replaceAll('\r','').split('const D=')[1].split(';\nconst pics=')[0]);
const [header,...rows]=fs.readFileSync('results/shap_GB.csv','utf8').trim().split(/\r?\n/).map(r=>r.split(','));
const vals=new Map(rows.map(r=>[r[0],D.names.map(c=>+r[header.indexOf(c)])]));
const code=fs.readFileSync('web/engine.js','utf8');
eval(code+'\n'+`
let e=0,delta=0;
for(const r of D.rows){
 const s=scores(r),f=explain(s.h),v=vals.get(r[18]);
 e=Math.max(e,Math.abs(s.p-r[20]),Math.abs(s.lr-r[21]));
 delta=Math.max(delta,...v.map((x,i)=>Math.abs(x-f[i])));
}
console.log({rows:D.rows.length,e,delta,expected});
assert(D.rows.length===7500&&e<1e-9&&delta<1e-7);
`)


