function vector(r){
 const raw=r.slice(0,18),one=D.cats.flatMap((c,i)=>c.map(k=>+(k===r[i+15])));
 const numeric=raw.slice(0,15).map((v,i)=>Math.fround((v-D.mean[i])/D.scale[i]));
 const lr=raw.slice(0,14).map((v,i)=>(([2,5,6,10].includes(i)?Math.log1p(v):v)-D.lm[i])/D.ls[i]);
 return {raw,h:numeric.concat(one),l:lr.concat(one)}
}
const sig=z=>1/(1+Math.exp(-z));
function scores(r){
 const {raw,h,l}=vector(r);
 let z=D.base;
 for(const tree of D.trees){
  let n=tree[0];
  while(n[0]!==-1)n=tree[h[n[0]]<=n[1]?n[2]:n[3]];
  z+=n[1]
 }
 const linear=D.coef.reduce((a,c,i)=>a+c*l[i],D.bias);
 return {raw,h,z,p:sig(z),lr:sig(linear)}
}
// Tree-path-dependent Shapley values. For each leaf, treat repeated splits
// on the same feature as one player. Sum over all subsets along its path.
const groups=[...Array(15).keys(),15,15,15,16,16,16,17,17,17,17,17,17];
const factorial=[1,1,2,6,24,120,720,5040,40320,362880];
const leaves=[];
let expected=D.base;
function paths(tree,index,route){
 const [f,t,left,right,count]=tree[index];
 if(f===-1){
  const cols=[...route.keys()],info=[...route.values()],q=info.map(x=>x[0]);
  expected+=t*q.reduce((a,v)=>a*v,1);
  leaves.push({cols,info,value:t});return;
 }
 for(let child of [left,right]){
  const r=new Map(route),[a,lower,upper]=r.get(f)||[1,-Infinity,Infinity];
  r.set(f,[a*tree[child][4]/count,child===right?Math.max(lower,t):lower,child===left?Math.min(upper,t):upper]);
  paths(tree,child,r)
 }
}
D.trees.forEach(t=>paths(t,0,new Map()));
function explain(h){
 const phi=new Float64Array(18);
 for(const {cols,info,value} of leaves){
  const n=cols.length;
  let matched=0;
  for(let i=0;i<n;i++) if(h[cols[i]]>info[i][1]&&h[cols[i]]<=info[i][2])matched|=1<<i;
  // A subset containing a known incompatible split has zero leaf value.
  for(let mask=matched;;mask=(mask-1)&matched){
   let x=value,k=0;
   for(let i=0;i<n;i++){if(mask&(1<<i))k++;else x*=info[i][0]}
   const plus=k?x*factorial[k-1]*factorial[n-k]/factorial[n]:0;
   const minus=k<n?x*factorial[k]*factorial[n-k-1]/factorial[n]:0;
   for(let i=0;i<n;i++)phi[groups[cols[i]]]+=(mask&(1<<i))?plus:-minus;
   if(mask===0)break;
  }
 }
 return Array.from(phi)
}
