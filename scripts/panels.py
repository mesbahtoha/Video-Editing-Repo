"""cut the borderless labelled 2x4 collage (432x288 cells); titles + their dark halo filled with FSR / shift-map inpainting"""
import cv2,numpy as np
X1={8:334}
def one(n):
    g=cv2.imread('raw/grid.jpg');r,c=(n-1)//2,(n-1)%2;p=g[r*288:r*288+288,c*432:c*432+432].copy()[1:287,2:430]
    H,W=p.shape[:2];y0,y1=10,48
    mn=p[y0:y1].astype(np.float32).min(2);q=mn-cv2.morphologyEx(mn,cv2.MORPH_OPEN,np.ones((13,13)))
    m=np.zeros((H,W),np.uint8);m[y0:y1]=((q>28)&(mn>120))*255
    xs=np.where(m[16:42].any(0))[0];gaps=np.where(np.diff(xs)>22)[0];x1=min(xs[gaps[0]] if len(gaps) else xs[-1],X1.get(n,999));m[:,x1+4:]=0;m[:,:10]=0
    K=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    w=cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,15))),K(13));T=110
    crop=p[:T].copy();mk=w[:T]
    if n==6:return n,p[52:]                                   # roof line behind the title: crop it away instead of inventing it
    if n in SHIFT:
        lab=cv2.cvtColor(crop,cv2.COLOR_BGR2Lab);s=lab.copy();cv2.xphoto.inpaint(lab,255-mk,s,cv2.xphoto.INPAINT_SHIFTMAP);f=cv2.cvtColor(s,cv2.COLOR_Lab2BGR).astype(np.float32)
        a=cv2.GaussianBlur((mk>0).astype(np.float32),(0,0),1.5)[...,None]
    elif n==7:
        f=crop.copy();cv2.xphoto.inpaint(crop,255-mk,f,cv2.xphoto.INPAINT_FSR_FAST);f=f.astype(np.float32);a=cv2.GaussianBlur((mk>0).astype(np.float32),(0,0),1.5)[...,None]
    else:                                                     # sky / smoke: smooth harmonic fill + cloud texture
        bx=np.zeros_like(mk);xs2=np.where(mk.any(0))[0];bx[0:54,0:min(xs2[-1]+8,340)]=255
        if n==8:bx[36:54,186:195]=0
        if n==4:bx[42:54,150:225]=0
        u=crop.astype(np.float32);k=(bx>0);u[k]=0;red=cv2.dilate(((crop[...,2].astype(int)-crop[...,1])>45).astype(np.uint8),np.ones((9,9)))>0 if n==8 else np.zeros_like(k);u[red]=0;wt=(~(k|red)).astype(np.float32)
        f=np.zeros_like(u);W0=np.zeros(k.shape,np.float32)
        for sg in (40,20,10,6):                               # push-pull: coarse to fine normalised blur
            nu=cv2.GaussianBlur(u*wt[...,None],(0,0),sg,borderType=cv2.BORDER_REFLECT);de=cv2.GaussianBlur(wt,(0,0),sg,borderType=cv2.BORDER_REFLECT)
            q=np.clip(de/.25,0,1)[...,None];f=f*(1-q)+(nu/np.maximum(de,1e-4)[...,None])*q
        f=cv2.GaussianBlur(f,(0,0),4)
        r=np.random.default_rng(n+3);t=np.zeros(k.shape,np.float32)
        for gx,am in ((9,1.),(18,.6),(36,.32),(80,.16)):t+=am*cv2.resize(r.normal(size=(max(2,gx//5),gx)).astype(np.float32),(k.shape[1],k.shape[0]),interpolation=cv2.INTER_CUBIC)
        f=f*(1+.055*t)[...,None];a=cv2.GaussianBlur(k.astype(np.float32),(0,0),3)[...,None]
        a=np.maximum(a,cv2.GaussianBlur((mk>0).astype(np.float32),(0,0),1.)[...,None]*k[...,None])
    o=p.copy();o[:T]=np.clip(crop*(1-a)+f*a,0,255);return n,o
SHIFT=(2,3)
if __name__=='__main__':
    V=[]
    for n in range(1,9):
        _,o=one(n);cv2.imwrite(f'assets/panel_{n:02d}.png',o);V.append(o[:110])
    cv2.imwrite('work/panels.jpg',cv2.resize(np.vstack([np.hstack(V[i:i+2]) for i in (0,2,4,6)]),None,fx=1.6,fy=1.6))
