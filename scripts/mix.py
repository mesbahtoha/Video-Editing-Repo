import numpy as np,soundfile as sf,json,subprocess,librosa
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import maximum_filter1d,uniform_filter1d,gaussian_filter1d
import sys;sys.path.insert(0,'scripts')
from shots import END
from script_data import SPEED as SP
SR=48000;N=int(END*SR)
db=lambda x:10**(x/20)
tl=json.load(open('work/tl.json'));V={i:sf.read(f'audio/v{i}.wav')[0] for i in (1,2,3)}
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
for s0,nb in ((g_(-7),30),(g_(3),20),(g_(23),28),(g_(3),20),(g_(7),7),(g_(37),99)):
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
g+=bump(0,.6,9)+bump(4.8,7.0,2)+bump(10.9,12.6,2.5)+bump(15.1,16.4,3.5)+bump(32.8,35.0,3)+bump(46.4,49,1.5)+bump(54.7,55.9,2.5)+bump(56.9,59.0,3)+bump(65.3,67.8,1.5)+bump(77.7,80.3,1.5)+bump(99.0,END,5)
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
put('boom',0,-8.5,3.2,st=OB)
for t,l in ((9.55,-24),(13.75,-20),(31.45,-20),(55.45,-20),(97.55,-26)):put('riser',t,l,1.5,st=1.4,fi=.3,fo=.07)
from shots import WHIP,SH
for t in sorted(WHIP):put('whoosh',t,-15,align=True,lp=5200)
for t in (3.15,8.02,14.20,23.79,40.20,44.27,46.23,53.30,59.09,71.22,75.73,89.65):put('whoosh',t,-21,align=True,lp=2600,rate=.85)
# campfire under talking shots, wind on the steppe
for t,d in ((0,3.5),(9.3,1.8),(16.5,2.2),(42.2,2.2),(46.3,2.8),(61.4,3.9),(74,1.9),(87,2.8),(91.8,2.5),(97.6,3.5)):put('ember',t,1,d,fi=.3,fo=.7)
for t,d,l in ((1.45,3.3,-22),(4.83,4.4,-20),(21.4,2.6,-20),(25.6,2.0,-22),(44.2,2.2,-21),(69.4,1.4,-24),(75.7,1.6,-23),(98.9,3.3,-22)):put('wind',t,l,d,fi=.4,fo=.8)
# hooves / army, bow and rope tension, steel
put('battle',1.5,-20,1.9,st=.6,fi=.3,fo=.6,lp=1800);put('battle',27.45,-22,1.9,st=.6,fi=.2,fo=.6,lp=1800);put('ship',1.6,-20,1.6,st=1,rate=1.5,fi=.2,fo=.2)
put('sword',20.51,-20,1.0,st=max(0,SW-.02),fo=.6,rate=.92);put('sword',11.0,-19,1.1,st=max(0,SW-.02),fo=.6)
put('battle',32.93,-9,3.0,fo=1.5);put('sword',33.35,-16,.9,st=max(0,SW-.02),fo=.4);put('sword',34.3,-19,.8,st=max(0,SW-.02),fo=.4,rate=.93)
put('sword',29.42,-21,.9,st=max(0,SW-.02),fo=.4);put('sword',51.45,-20,.9,st=max(0,SW-.02),fo=.4);put('sword',52.4,-22,.9,st=max(0,SW-.02),fo=.4,rate=.93)
put('ship',27.5,-20,1.8,fi=.2,fo=.5);put('ship',30.6,-23,2.0,st=2,fi=.2,fo=.6);put('ship',81.7,-24,1.8,st=2,fi=.2,fo=.6)
put('breach',56.98,-13,2.2,st=onset('breach'),fo=1.6);put('cannon',35.08,-21,1.2,fo=.8,lp=900)
put('battle',94.2,-17,1.5,fi=.05,fo=.8)
for t,l in ((4.90,-14),(10.98,-10),(15.21,-8),(21.53,-15),(32.93,-8),(38.22,-16),(46.72,-17),(54.79,-11),(56.98,-8),(65.40,-10),(77.76,-10),(84.31,-14),(99.15,-9)):put('boom',t,l,2.4,st=max(0,OB-.01),fo=1.4)
put('horn',15.3,-17,2.6,fi=.05,fo=1.4);put('horn',57.1,-17,2.6,fi=.05,fo=1.4);put('horn',99.3,-19,2.8,fi=.1,fo=1.6)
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
