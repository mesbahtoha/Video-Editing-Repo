import sys;sys.path.insert(0,'scripts')
import numpy as np,soundfile as sf,json
from script_data import *
SPEED=1.18;FPS=30;CLIPGAP=.24
W={int(k):v for k,v in json.load(open('work/words.json')).items()}
segs=[];t=0
for nb,(i,lo,hi) in enumerate(BLOCKS):
    x,sr=sf.read(f'audio/v{i}.wav');h=480;e=20*np.log10(np.sqrt(np.convolve(x**2,np.ones(960)/960,'same')[::h])+1e-7)
    s=e>-40;S=[];on=None
    for j,v in enumerate(np.append(s,False)):
        if v and on is None:on=j
        if not v and on is not None:
            if S and on/100-S[-1][1]<.17:S[-1][1]=j/100
            elif j-on>4:S.append([on/100,j/100])
            on=None
    S=[q for q in S if q[1]>lo and q[0]<hi]
    for u,v in EXC.get(i,[]):      # drop stumbles
        T=[]
        for a,b in S:
            if b<=u or a>=v:T.append([a,b]);continue
            if a<u-.02:T.append([a,u])
            if b>v+.02:T.append([v,b])
        S=T
    for n,(a,b) in enumerate(S):
        g=(a-S[n-1][1]) if n else 9
        want=.075
        for (c,tb),v in BEATS.items():
            if c==i and abs(tb-a)<.2: want=v
        want=min(want,g) if n else CLIPGAP*(nb>0)+.03
        # lead-in taken from source right before the onset, so A/V stays continuous
        pre=min(want*.6,.35);post=want-pre
        if n: segs[-1][2]+=post
        segs.append([i,a-pre,b]) 
    segs[-1][2]+=.12
out=[]
for i,a,b in segs:
    d=(b-a)/SPEED;out.append([i,a,b,t,t+d]);t+=d
def m(i,x,end=False):
    c=sorted((o for o in out if o[0]==i),key=lambda o:o[1]);pv=None
    for o in c:
        if o[1]-1e-6<=x<=o[2]: return o[3]+(x-o[1])/SPEED
        if x<o[1]: return pv[4] if end and pv else o[3]
        pv=o
    return pv[4]
def kept(i,a,b): # is this word still in the cut?
    return sum(max(0,min(b,o[2])-max(a,o[1])) for o in out if o[0]==i)>.55*(b-a)
caps=[]
for i,ws in G:
    L=[]
    for d,p,q in ws:
        a,b=(p,q) if isinstance(p,float) else (W[i][p][1],W[i][q][2]);
        if kept(i,a,b):L.append([d,m(i,a+.01)-.03,m(i,b,True)])
    if L:caps.append(L)
caps.sort(key=lambda c:c[0][1])
flat=[c for c in caps]
for n,c in enumerate(caps):
    nx=caps[n+1][0][1] if n+1<len(caps) else t
    c.append(min(nx,c[-1][2]+.35))
json.dump(dict(segs=out,caps=caps,dur=t),open('work/tl.json','w'),ensure_ascii=False,indent=0)
print('dur',round(t,2),'segs',len(out))
if __name__=='__main__':
    F={i:np.load(f'work/face{i}.npz') for i in (1,2,3,4,5,6)}
    for c in caps:
        print(f"{c[0][1]:.2f}-{c[-1]:.2f}",' '.join(w[0] for w in c[:-1]),end='  | ')
    # gaze on output timeline
    N=int(t*FPS);B=np.zeros(N);Hr=np.zeros(N)
    for k in range(N):
        tt=k/FPS;o=next(o for o in out if o[3]<=tt<o[4]+1e-9);z=F[o[0]];n=list(z['names']);f=min(int((o[1]+(tt-o[3])*SPEED)*z['fps']),len(z['B'])-1)
        B[k]=(z['B'][f,n.index('eyeLookDownLeft')]+z['B'][f,n.index('eyeLookDownRight')])/2
    np.save('work/gaze_out.npy',B)
    bad=B>.60;print('\nbad runs:',end=' ');on=None
    for k in range(N+1):
        v=k<N and bad[k]
        if v and on is None:on=k
        if not v and on is not None:
            if k-on>=4:print(f'{on/30:.2f}-{k/30:.2f}',end=' ')
            on=None
    print('\nper sec:',' '.join(f'{s}:{100*np.median(B[s*30:s*30+30]):.0f}' for s in range(int(t))))
