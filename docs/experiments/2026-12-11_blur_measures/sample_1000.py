# Off-Colab scratch (2026-12-11): the 1,000-crop check of the approved cut-offs. 1,000 of the 2,956
# local crops, round-robin across 257 photos (at most 4 per photo, seed 20261211), sorted by
# coralid.focus.blur_status; one grid of up to 30 random crops per outcome and one by predicted
# genus. Input: focus_all_joined.parquet from analyse_local.py. The grids stay off the public repo.
import pandas as pd,numpy as np,cv2
from pathlib import Path
from coralid.focus import region, blur_status
from coralid.masks import load_mask_json
from coralid.images import load_in_mask_frame
import sys
D=Path(sys.argv[1]); OUT=Path(sys.argv[2])  # usage: python sample_1000.py DATA OUTDIR
A=pd.read_parquet(D/'focus_all_joined.parquet').drop_duplicates('uid').reset_index(drop=True)
A['status']=blur_status(A.lap_norm_224,A.inner_px_224)
rng=np.random.default_rng(20261211)
A['r']=rng.random(len(A)); A['rank']=A.groupby('image_name').r.rank()
S=A.sort_values(['rank','r']).head(1000).copy()   # round-robin across photos
print('photos',S.image_name.nunique(),'per photo max',S.image_name.value_counts().max())
print(S.status.value_counts().to_dict())
print(S.groupby('set').status.value_counts().unstack(fill_value=0))
g=S.groupby('predicted_genus').status.value_counts().unstack(fill_value=0)
g['n']=g.sum(1); g['flag%']=((g.get('blurred',0)+g.get('drop',0))/g.n*100).round(0)
print(g.sort_values('n',ascending=False).to_string())
S.drop(columns=['r','rank']).to_csv(OUT/'sample1000.csv',index=False)
cache={}
def tile(r,side=200):
    name,cid=r.uid.split('#')
    if name not in cache:
        mf=load_mask_json(D/'json'/(Path(name).stem+'.json')); cache.clear(); cache[name]=(mf,load_in_mask_frame(D/'photos'/name,*mf.frame))
    mf,img=cache[name]; ann=mf.by_id()[int(cid)]
    crop,mask=region(img,ann['bbox'],ann['segmentation'])
    h,w=crop.shape[:2]; f=side/max(h,w)
    c=cv2.resize(crop,(max(1,round(w*f)),max(1,round(h*f))),interpolation=cv2.INTER_AREA)
    m=cv2.resize(mask.astype(np.uint8),(c.shape[1],c.shape[0]),interpolation=cv2.INTER_NEAREST)
    cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=cv2.cvtColor(c,cv2.COLOR_RGB2BGR); cv2.drawContours(c,cn,-1,(255,255,0),1)
    t=np.full((side+48,side+10,3),255,np.uint8); t[5:5+c.shape[0],5:5+c.shape[1]]=c
    cv2.putText(t,f"{r.lap_norm_224:.3f} {str(r.predicted_genus)[:12]}",(4,side+22),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,0,0),1,cv2.LINE_AA)
    cv2.putText(t,r.uid[:24],(4,side+40),cv2.FONT_HERSHEY_SIMPLEX,0.36,(90,90,90),1,cv2.LINE_AA)
    return t
def grid(rows,title,fn,per=6):
    ts=[tile(r) for _,r in rows.sort_values('image_name').iterrows()]
    blank=np.full_like(ts[0],255)
    while len(ts)%per: ts.append(blank)
    g=np.vstack([np.hstack(ts[i:i+per]) for i in range(0,len(ts),per)])
    hdr=np.full((36,g.shape[1],3),255,np.uint8); cv2.putText(hdr,title,(6,24),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)
    cv2.imwrite(str(OUT/fn),np.vstack([hdr,g]),[cv2.IMWRITE_JPEG_QUALITY,85])
for st,name,lab in [('ok','1_kept','KEPT (>= 0.055)'),('blurred','2_unidentifiable','UNIDENTIFIABLE (0.016-0.055)'),('drop','3_dropped','DROPPED (< 0.016)')]:
    d=S[S.status==st]; k=min(30,len(d)); rows=d.sample(k,random_state=1)
    grid(rows,f"{lab}: {k} random of {len(d)} in the 1,000-crop sample. Value = lap_norm_224, then predicted genus.",f"{name}.jpg")
# genus grid: top 6 genera, 3 kept + 3 unidentifiable each
top=S.predicted_genus.value_counts().index[:6]; parts=[]
for gname in top:
    d=S[S.predicted_genus==gname]
    parts+= [d[d.status=='ok'].sample(3,random_state=2), d[d.status.isin(['blurred','drop'])].sample(min(3,(d.status.isin(['blurred','drop'])).sum()),random_state=2)]
G=pd.concat(parts)
ts=[]
for gname in top:
    row=[tile(r) for _,r in G[G.predicted_genus==gname].iterrows()]
    while len(row)<6: row.append(np.full_like(row[0],255))
    ts.append(np.hstack(row))
g=np.vstack(ts); hdr=np.full((36,g.shape[1],3),255,np.uint8)
cv2.putText(hdr,"By predicted genus (6 commonest): left 3 kept, right 3 flagged (unidentifiable or dropped)",(6,24),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)
cv2.imwrite(str(OUT/'4_by_genus.jpg'),np.vstack([hdr,g]),[cv2.IMWRITE_JPEG_QUALITY,85])
print('top genera',list(top))
