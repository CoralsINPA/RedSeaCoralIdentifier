# Off-Colab scratch (2026-12-11): audit grid of the 40 crops nearest the cut-off lap_norm_224 = 0.055
# (20 just below = would be routed to unidentifiable, 20 just above = kept); crops with fewer than
# 2,000 interior pixels left out. Usage: python audit_grid.py DATA OUTDIR
# Tile: bounding-box crop, longest side 240 px, mask outline in cyan, value, FLAG/ok, uid.
import pandas as pd,numpy as np,cv2,json
from pathlib import Path
from coralid.focus import region
from coralid.masks import load_mask_json
from coralid.images import load_in_mask_frame
import sys
D=Path(sys.argv[1]); OUT=Path(sys.argv[2]); T0=0.055
# focus_all_joined.parquet is written by analyse_local.py
F=pd.read_parquet(D/'focus_all_joined.parquet'); A=F.drop_duplicates('uid').copy()
A=A[A.inner_px_224>=2000]
A['d']=A.lap_norm_224-T0
below=A[A.d<0].nlargest(20,'d'); above=A[A.d>=0].nsmallest(20,'d')
sel=pd.concat([below.assign(side='below'),above.assign(side='above')]).sort_values('lap_norm_224').reset_index(drop=True)
tiles=[];cache={}
for _,r in sel.iterrows():
    name,cid=r.uid.split('#'); cid=int(cid)
    if name not in cache:
        mf=load_mask_json(D/'json'/(Path(name).stem+'.json')); cache={name:(mf,load_in_mask_frame(D/'photos'/name,*mf.frame))}
    mf,img=cache[name]; ann=mf.by_id()[cid]
    crop,mask=region(img,ann['bbox'],ann['segmentation'])
    h,w=crop.shape[:2]; f=240/max(h,w)
    c=cv2.resize(crop,(max(1,round(w*f)),max(1,round(h*f))),interpolation=cv2.INTER_AREA)
    m=cv2.resize(mask.astype(np.uint8),(c.shape[1],c.shape[0]),interpolation=cv2.INTER_NEAREST)
    cnts,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=cv2.cvtColor(c,cv2.COLOR_RGB2BGR); cv2.drawContours(c,cnts,-1,(255,255,0),1)
    tile=np.full((290,250,3),255,np.uint8); tile[5:5+c.shape[0],5:5+c.shape[1]]=c
    col=(0,0,200) if r.side=='below' else (0,140,0)
    cv2.putText(tile,f"{r.lap_norm_224:.3f} {'FLAG' if r.side=='below' else 'ok'}",(5,262),cv2.FONT_HERSHEY_SIMPLEX,0.5,col,1,cv2.LINE_AA)
    cv2.putText(tile,f"{r.uid[:-4] if False else r.uid}"[:30],(5,282),cv2.FONT_HERSHEY_SIMPLEX,0.4,(60,60,60),1,cv2.LINE_AA)
    tiles.append(tile)
rows=[np.hstack(tiles[i:i+8]) for i in range(0,40,8)]
g=np.vstack(rows)
hdr=np.full((40,g.shape[1],3),255,np.uint8)
cv2.putText(hdr,f"Blur audit: 40 crops nearest the cut-off lap_norm_224 = {T0} (red FLAG = routed to unidentifiable, green ok = kept). Sorted low to high.",(8,26),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),1,cv2.LINE_AA)
out=str(OUT/'blur_audit_grid.jpg')
cv2.imwrite(out,np.vstack([hdr,g]),[cv2.IMWRITE_JPEG_QUALITY,88])
sel[['uid','lap_norm_224','side','predicted_genus','inner_px_224','set']].to_csv(OUT/'blur_audit_grid.csv',index=False)
print(out, sel.side.value_counts().to_dict(), sel.lap_norm_224.min().round(4), sel.lap_norm_224.max().round(4))
