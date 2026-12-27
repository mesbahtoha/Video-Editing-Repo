import numpy as np,soundfile as sf,json,subprocess,librosa
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import maximum_filter1d,uniform_filter1d,gaussian_filter1d
import sys;sys.path.insert(0,'scripts')
from shots import END
SR=48000;N=int(END*SR);SP=1.18
db=lambda x:10**(x/20)
tl=json.load(open('work/tl.json'));V={i:sf.read(f'audio/v{i}.wav')[0] for i in (1,2,3,4,5,6)}
# ---- voice: splice at source speed with 6 ms equal-power joins, then one pitch-preserving stretch
S=tl['segs'];M=int(S[-1][4]*SP*SR)+SR;v=np.zeros(M);F=int(.006*SR)
for i,a,b,t0,t1 in S:
    p=int(round(t0*SP*SR));n=int(round((t1-t0)*SP*SR));s0=int(round(a*SR));x=V[i][max(0,s0-F//2):s0+n+F//2].copy()
    w=np.ones(len(x));r=np.sin(np.linspace(0,np.pi/2,F))**2;w[:F]=r;w[-F:]=r[::-1];q=max(0,p-F//2);v[q:q+len(x)]+=(x*w)[:M-q]
sf.write('work/vjoin.wav',v,SR,subtype='FLOAT')
subprocess.run(['ffmpeg','-y','-v','error','-i','work/vjoin.wav','-af',f'rubberband=tempo={SP}:formant=preserved:pitchq=quality:window=standard','-c:a','pcm_f32le','work/vstr.wav'],check=True)
y=sf.read('work/vstr.wav')[0]
# measure & remove the stretcher's latency against the un-stretched envelope
h=240
def env(x,k):e=np.sqrt(uniform_filter1d(x**2,k)[::1]+1e-12);return e
e1=env(v,960);t=np.arange(0,END-1,h/SR);A=np.interp(t*SP*SR,np.arange(len(e1)),e1);e2=env(y,960);B=np.interp(t*SR,np.arange(len(e2)),e2)
best=max(range(-40,41),key=lambda k:np.corrcoef(A[60:-60],np.roll(B,k)[60:-60])[0,1]);lag=best*h;print('stretch lag ms',best*5)
y=np.roll(y,lag);y=np.pad(y,(0,max(0,N-len(y))))[:N]
def lufs(x):
    sf.write('work/_l.wav',x,SR,subtype='FLOAT');o=subprocess.run('ffmpeg -nostats -i work/_l.wav -af ebur128=peak=true -f null -',shell=True,capture_output=True,text=True).stderr
    o=o[o.rfind('Summary'):];return float(o.split('I:')[1].split()[0]),float(o.split('Peak:')[1].split()[0])
L=lufs(y);y*=db(-15.0-L[0]);print('voice',L)
np.save('work/voice_out.npy',y.astype(np.float32))
# ---- music
def load(n):
    x,_=librosa.load(f'audio/sfx/{n}.mp3',sr=SR,mono=False);return x if x.ndim==2 else np.stack([x,x])
mu=load('music');bar=60/70*4
def seg(o0,o1,s0,xf=.10):
    s=int(s0*SR);n=int((o1-o0+xf)*SR);p=max(0,s-int(xf*SR/2)) if o0>0 else s;x=mu[:,p:p+n+int(xf*SR)].copy()
    q=int(o0*SR)-(s-p);k=int(xf*SR);r=np.sin(np.linspace(0,np.pi/2,k))
    if o0>0:x[:,:k]*=r
    x[:,-k:]*=r[::-1];return q,x
m=np.zeros((2,N+SR*8))
b1=60/70;L0=10.43                       # measured beat grid of music.mp3 (70 BPM)
g_=lambda n:L0+n*b1
# intro ney -> war drums | tension loop | climax from Kosedag to the empire | lessons: tension loops | climax tail + resolve
o=0
for s0,nb in ((g_(-7),30),(g_(3),20),(g_(23),28),(g_(3),20),(g_(7),16),(g_(37),99)):
    o1=min(o+nb*b1,END+.2);q,x=seg(o,o1,s0);n=min(x.shape[1],m.shape[1]-q);m[:,q:q+n]+=x[:,:n];print('music %.2f-%.2f src %.2f'%(o,o1,s0));o=o1
    if o>=END:break
m=m[:,:N];Lm=lufs(m.T);print('music',Lm);m*=db(-16.5-Lm[0])
# duck: -18.5 dB under voice (~12%), opens in pauses
e=np.sqrt(uniform_filter1d(y**2,2400));act=(20*np.log10(e+1e-7)>-38).astype(float)
act=maximum_filter1d(act,int(.11*SR));k=int(.05*SR);a2=gaussian_filter1d(act[::48],38)
duck=np.interp(np.arange(N),np.arange(0,N,48),a2)
g=-16.2*duck-3.5*(1-duck)
def bump(t0,t1,d,r0=.25,r1=.7):
    t=np.arange(N)/SR;return d*np.clip((t-t0+r0)/r0,0,1)*np.clip((t1+r1-t)/r1,0,1)
g+=bump(0,.6,9)+bump(9.9,12.0,2)+bump(15.4,17.0,2.5)+bump(41.0,44.4,3)+bump(57.5,58.6,2.5)+bump(63.3,65.0,3.5)+bump(67.6,70,1.5)+bump(94.3,96.3,2)+bump(106.5,109.8,5)
mud=lambda x:x-(1-db(-2.5))*sosfiltfilt(butter(2,[1200,4200],'band',fs=SR,output='sos'),x)*.8   # keep consonant range clear
m=np.stack([mud(c) for c in m]);mus=m*db(g)
f=np.clip((END-np.arange(N)/SR)/1.6,0,1);mus*=f
# ---- sfx (peak-normalised, level = peak dBFS)
sfx=np.zeros((2,N+SR*10));C={}
def put(n,t,lv,dur=None,fi=.0,fo=.3,st=0.,rate=1.,rev=False,lp=None,align=False):
    if n not in C:
        x=load(n);x=x/np.abs(x).max();C[n]=x
    x=C[n][:,int(st*SR):]
    if rate!=1:x=np.stack([np.interp(np.arange(0,x.shape[1]-1,rate),np.arange(x.shape[1]),c) for c in x])
    if rev:x=x[:,::-1]
    if dur:x=x[:,:int(dur*SR)]
    if lp:x=sosfiltfilt(butter(2,lp,fs=SR,output='sos'),x)
    x=x.copy();n1=x.shape[1]
    if align:                         # land the loudest moment on t
        ee=uniform_filter1d((x**2).sum(0),480);t-=np.argmax(ee)/SR
        if t<0:x=x[:,int(-t*SR):];t=0;n1=x.shape[1]
    lv+={'whoosh':5,'wind':8,'chain':5,'ship':7,'harbor':7,'cannon':4,'breach':3.5,'boom':3,'horn':4,'riser':4,'sword':0,'battle':0,'ember':0}[n]
    k=min(int(fo*SR),n1);x[:,-k:]*=np.linspace(1,0,k)**1.5
    if fi:k=min(int(fi*SR),n1);x[:,:k]*=np.linspace(0,1,k)
    q=int(t*SR);e=min(q+n1,sfx.shape[1]);sfx[:,q:e]+=x[:,:e-q]*db(lv)
def onset(n):
    x=load(n);e=uniform_filter1d((x**2).sum(0),240);return np.argmax(e>e.max()*.12)/SR
OB=onset('boom');SW=onset('sword');print('onsets',OB,SW)
put('boom',0,-8.5,3.2,st=OB);put('riser',14.0,-24,1.5,st=1.4,fi=.3,fo=.08);put('riser',39.6,-20,1.5,st=1.4,fi=.3,fo=.06);put('riser',61.9,-20,1.55,st=1.4,fi=.3,fo=.06)
for t in (1.66,12.07,17.04,25.96,32.40,51.85,72.14,84.72):put('whoosh',t,-15,align=True,lp=5200)
for t in (4.90,8.32,19.23,29.40,34.27,46.03,53.71,60.10,75.31,82.24,88.60,102.12):put('whoosh',t,-21,align=True,lp=2600,rate=.85)
# embers in every camp / talking shot at the open, wind on the steppe
for t,d in ((0,4),(13.5,3.9),(27.8,3),(64.9,3.9),(91.6,3),(106.4,3.4)):put('ember',t,1,d,fi=.3,fo=.7)
for t,d,l in ((1.66,3.0,-22),(8.32,3.6,-23),(12.07,3.2,-20),(34.2,5.6,-21),(47.0,2.6,-24),(51.8,4.8,-22),(75.3,2.2,-24),(84.7,2.4,-24),(106.3,3.5,-22)):put('wind',t,l,d,fi=.4,fo=.8)
# caravan: timber creak + far hooves ; archer: rope tension then steel ; camp drill: sabres
put('ship',1.7,-20,1.9,fi=.2,fo=.5);put('ship',13.5,-19,2.0,st=2,fi=.2,fo=.6);put('ship',4.9,-22,1.8,st=4,fi=.2,fo=.5)
put('battle',1.7,-22,1.8,st=.6,fi=.3,fo=.6,lp=1800);put('battle',17.04,-15,2.6,fi=.02,fo=1.4)
put('ship',24.6,-15,1.3,st=1.0,rate=1.5,fi=.2,fo=.15)
put('sword',25.98,-17,.95,st=max(0,SW-.02),fo=.5);put('sword',29.42,-19,.9,st=max(0,SW-.02),fo=.5,rate=.92);put('sword',60.12,-24,1.2,st=.1,fi=.1,fo=.4)
put('chain',18.2,-27,1.8,fi=.2,fo=.8)
for t,l in ((4.30,-14),(9.10,-13),(15.47,-10),(41.07,-9),(57.72,-15),(63.41,-8),(67.73,-10),(94.39,-13),(106.75,-9)):put('boom',t,l,2.4,st=max(0,OB-.01),fo=1.4)
put('battle',42.36,-9,5.4,fo=2.4);put('boom',42.36,-8,3,st=max(0,OB-.01),fo=2);put('breach',46.03,-15,1.9,st=onset('breach'),fo=1.4)
put('horn',42.5,-18,2.6,fi=.05,fo=1.4);put('horn',63.5,-16,2.8,fi=.05,fo=1.5);put('horn',106.9,-20,2.8,fi=.1,fo=1.6)
s=sfx[:,:N]
# sfx tuck under speech a little after their transient
s=s*db(-4.5*np.interp(np.arange(N),np.arange(0,N,48),gaussian_filter1d(a2,40)))*f
np.savez('work/stems.npz',v=y.astype(np.float32),m=mus.astype(np.float32),s=s.astype(np.float32))
mix=np.stack([y,y])+mus+s
# ---- master: 4x oversampled look-ahead limiter -> -14 LUFS / TP<-1
from scipy.signal import resample_poly
def lim(x,c):
    u=np.abs(resample_poly(x,4,1,axis=1)).max(0)[:x.shape[1]*4].reshape(-1,4).max(1);w=int(.004*SR);r=np.minimum(1,c/np.maximum(maximum_filter1d(u,2*w+1),1e-9))
    r=uniform_filter1d(r,w);a=np.exp(-1/(.08*SR));o=np.empty_like(r);p=1.
    for i,z in enumerate(r.tolist()):
        p=z if z<p else z+(p-z)*a;o[i]=p
    return x*uniform_filter1d(o,64)
G=db(-14-lufs(mix.T)[0])
for _ in range(3):
    o=lim(mix*G,db(-1.5));l=lufs(o.T);print('master',l);G*=db(-14-l[0])
sf.write('work/mix.wav',o.T,SR,subtype='PCM_24')
q=act>.5;r=lambda x:20*np.log10(np.sqrt((x[...,q]**2).mean())+1e-9);print('under speech  voice %.1f music %.1f sfx %.1f dBFS'%(r(y),r(mus),r(s)),' in gaps music %.1f'%(20*np.log10(np.sqrt((mus[:,~q]**2).mean()))),'gap share',(~q).mean())
