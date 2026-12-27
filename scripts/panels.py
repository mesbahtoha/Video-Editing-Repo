"""cut the labelled 2x4 collage into clean panels: no grid lines, title text removed by mask + inpaint"""
import cv2,numpy as np
g=cv2.imread('raw/grid.jpg');tops=[1,291,579,868];bots=[285,573,862,1151];V=[]
for n in range(1,9):
    r,c=(n-1)//2,(n-1)%2;p=g[tops[r]:bots[r],(2 if c==0 else 436):(427 if c==0 else 862)].copy()
    dark=r==2 or n in (7,8)          # panels 5-8 carry dark text except 6
    y0,y1=(12,44);band=p[y0:y1].astype(np.float32).mean(2)
    # find polarity by looking at the band extremes
    med=np.median(band);lo,hi=np.percentile(band,1),np.percentile(band,99);inv=(med-lo)>(hi-med)
    q=(cv2.GaussianBlur(band,(0,0),14)-band) if inv else (band-cv2.GaussianBlur(band,(0,0),14))
    m=np.zeros(p.shape[:2],np.uint8);m[y0:y1]=(q>18)*255
    ys,xs=np.where(m[14:42]);x0,x1=xs.min(),xs.max()
    m=cv2.dilate(m,np.ones((7,7),np.uint8))
    o=cv2.inpaint(p,m,5,cv2.INPAINT_TELEA)
    # soften only the filled strokes so no patch or ghost lettering is left (video grain adds texture later)
    a=(cv2.GaussianBlur(cv2.dilate(m,np.ones((5,5),np.uint8)),(0,0),2.5)/255.)[...,None]
    if n==4: sm=cv2.GaussianBlur(o,(0,0),1.2)                       # stone wall: keep joints
    else: sm=cv2.GaussianBlur(o,(0,0),6)
    o=np.clip(o*(1-a)+a*sm,0,255).astype(np.uint8)
    cv2.imwrite(f'assets/panel_{n:02d}.png',o);print(n,p.shape,'inv',inv,x0,x1)
    V.append(cv2.resize(o,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)[:560,:850])
cv2.imwrite('work/panels.jpg',np.vstack([np.hstack([a[:300] for a in V[i:i+2]]) for i in (0,2,4,6)]))
