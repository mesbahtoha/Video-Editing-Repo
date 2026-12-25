"""Remove only the loose hair hanging over the upper lip. No painted colour: thin dark strands are
closed with the real skin/lip pixels next to them, fading softly into the untouched moustache."""
import cv2,numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
O=[61,185,40,39,37,0,267,269,270,409,291];I=[78,191,80,81,82,13,312,311,310,415,308];S=3
LW=np.array([.114,.587,.299],np.float32)
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def geom(p):
    q=p[O,:2];w=np.hypot(*(q[-1]-q[0]));ang=np.degrees(np.arctan2(*(q[-1]-q[0])[::-1]));c=(q[0]+q[-1])/2
    M=cv2.getRotationMatrix2D((float(c[0]),float(c[1])),ang,S);return w,c,M
WH=(450,330)
def delta(f,p):
    w,c,M=geom(p);W,H=WH;M=M.copy();M[0,2]+=W/2-c[0];M[1,2]+=H*.6-c[1];wp=w*S
    a=cv2.warpAffine(f,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    def line(ix):
        r=(M[:,:2]@p[ix,:2].T).T+M[:,2];r=r[np.argsort(r[:,0])];x=np.arange(W)
        return gaussian_filter1d(PchipInterpolator(r[:,0]+np.arange(11)*1e-3,r[:,1])(np.clip(x,r[0,0],r[-1,0])),6),np.clip((x-r[0,0])/(r[-1,0]-r[0,0]),0,1)
    g,u=line(O);n,_=line(I);yy=np.arange(H)[:,None].astype(np.float32)
    # strands -> neighbouring real skin
    k=lambda s:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(s*wp)|1,int(s*wp)|1))
    b=cv2.GaussianBlur(a,(0,0),1.5);cl=cv2.morphologyEx(b,cv2.MORPH_CLOSE,k(.085));cl=cv2.GaussianBlur(cl,(0,0),.022*wp)
    dk=cl@LW-b@LW;m=cv2.GaussianBlur(ss(dk,5,22).astype(np.float32),(0,0),2.2)
    lipT=np.maximum(n-g,.03*wp)
    zone=ss(yy,(g-TOP*wp)[None],(g+.012*wp)[None])*(1-ss(yy,(g+.3*lipT)[None],(g+.62*lipT)[None]))*(ss(u,.02,.16)*(1-ss(u,.84,.98)))[None]
    d=(cl-.0-a)*(m*zone)[...,None]
    return d,M
TOP=.045
def paste(f,d,M):
    h,w=f.shape[:2];dl=cv2.warpAffine(d,cv2.invertAffineTransform(M),(w,h),flags=cv2.INTER_AREA)
    return np.clip(f.astype(np.float32)+dl,0,255).astype(np.uint8)
def trim(f,p):
    return paste(f,*delta(f,p))
