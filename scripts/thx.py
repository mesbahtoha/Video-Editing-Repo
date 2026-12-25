# extract moustache-trimmed talking-head source frames (one process per clip)
import sys;sys.path.insert(0,'scripts')
import json,cv2,numpy as np
from scipy.signal import savgol_filter
from shots import SH,END
import stache
cv2.setNumThreads(1)
tl=json.load(open('work/tl.json'));S=tl['segs'];SP=1.15
def src(t,fps,n):
    o=next((o for o in S if o[3]<=t<o[4]),S[-1]);return o[0],o[1]+(t-o[3])*SP
def sched():
    R={}
    for n,s in enumerate(SH):
        if s[1]!='TH':continue
        e=SH[n+1][0] if n+1<len(SH) else END
        a,b=round(s[0]*30),round(e*30)+8
        cl=src(s[0]+.05,30,0)[0]
        for f in range(a,b):
            c,x=src(f/30+1e-4,30,0)
            if c!=cl: x=None
            R[(n,f)]=(cl,x)
    # hold the last valid frame inside dissolve tails / clip changes
    last=None;O={}
    for k in sorted(R):
        c,x=R[k]
        if x is None: x=last
        last=x;O[k]=(c,x)
    return O
if __name__=='__main__':
    i=int(sys.argv[1]);cap=cv2.VideoCapture(f'raw/c{i}.mp4');fps=cap.get(5);z=np.load(f'work/face{i}.npz');L=z['L']
    L=savgol_filter(L,5,2,axis=0)
    need=sorted({min(int(x*fps),len(L)-1) for c,x in sched().values() if c==i})
    nd=set(need);k=0
    while k<=need[-1]:
        ok=cap.grab()
        if not ok:break
        if k in nd:
            _,f=cap.retrieve();cv2.imwrite(f'work/thf/{i}_{k}.png',stache.trim(f,L[k]),[cv2.IMWRITE_PNG_COMPRESSION,1])
        k+=1
    np.save(f'work/facec{i}.npy',savgol_filter(np.stack([L[:,168,0],L[:,168,1],L[:,152,1]],1),31,2,axis=0))
    print(i,len(need),need[-1],k)
