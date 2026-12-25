import numpy as np,soundfile as sf,json,subprocess,librosa
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import maximum_filter1d,uniform_filter1d,gaussian_filter1d
SR=48000;END=95.5;N=int(END*SR);SP=1.15
db=lambda x:10**(x/20)
tl=json.load(open('work/tl.json'));V={i:sf.read(f'audio/v{i}.wav')[0] for i in (1,2,3,4)}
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
def seg(o0,o1,b0,xf=.10):
    s=int(b0*bar*SR);n=int((o1-o0+xf)*SR);p=max(0,s-int(xf*SR/2)) if o0>0 else s;x=mu[:,p:p+n+int(xf*SR)].copy()
    q=int(o0*SR)-(s-p);k=int(xf*SR);r=np.sin(np.linspace(0,np.pi/2,k))
    if o0>0:x[:,:k]*=r
    x[:,-k:]*=r[::-1];return q,x
m=np.zeros((2,N+SR*8))
B=bar
for o0,o1,b0 in ((0,16*B,0),(16*B,18*B,12),(18*B,24.75*B,4),(24.75*B,END+.3,14)):
    q,x=seg(o0,o1,b0);n=min(x.shape[1],m.shape[1]-q);m[:,q:q+n]+=x[:,:n]
m=m[:,:N];Lm=lufs(m.T);print('music',Lm);m*=db(-16.5-Lm[0])
# duck: -18.5 dB under voice (~12%), opens in pauses
e=np.sqrt(uniform_filter1d(y**2,2400));act=(20*np.log10(e+1e-7)>-38).astype(float)
act=maximum_filter1d(act,int(.11*SR));k=int(.05*SR);a2=gaussian_filter1d(act[::48],38)
duck=np.interp(np.arange(N),np.arange(0,N,48),a2)
g=-16.2*duck-3.5*(1-duck)
def bump(t0,t1,d,r0=.25,r1=.7):
    t=np.arange(N)/SR;return d*np.clip((t-t0+r0)/r0,0,1)*np.clip((t1+r1-t)/r1,0,1)
g+=bump(0,.5,2)+bump(5.5,6.8,2.5)+bump(8.3,9.2,2.5)+bump(19.3,20.8,2.5)+bump(39.2,40.2,3)+bump(54.7,58.0,3)+bump(60.9,62.5,3.5)+bump(66.4,67.7,3)+bump(76.5,77.6,3)+bump(91.65,95.5,4)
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
    lv+={'whoosh':5,'wind':8,'chain':5,'ship':7,'harbor':7,'cannon':4,'breach':3.5,'boom':3,'horn':4,'riser':4}[n]
    k=min(int(fo*SR),n1);x[:,-k:]*=np.linspace(1,0,k)**1.5
    if fi:k=min(int(fi*SR),n1);x[:,:k]*=np.linspace(0,1,k)
    q=int(t*SR);e=min(q+n1,sfx.shape[1]);sfx[:,q:e]+=x[:,:e-q]*db(lv)
def onset(n):
    x=load(n);e=uniform_filter1d((x**2).sum(0),240);return np.argmax(e>e.max()*.12)/SR
OC,OB,OR=onset('cannon'),onset('boom'),onset('breach');print('onsets',OC,OB,OR)
put('boom',0,-9,3.2,st=OB);put('riser',0.0,-22,1.98,fi=.3,fo=.08)
for t in (2.00,10.15,14.76,20.98,37.15,64.47,70.07,79.82):put('whoosh',t,-15,align=True,lp=5200)
for t in (4.22,22.89,31.17,43.73,58.45,74.91,86.32):put('whoosh',t,-21,align=True,lp=2600,rate=.85)
put('wind',2.0,-22,3.9,fi=.5,fo=.9);put('wind',11.9,-24,2.8,fi=.4,fo=.6);put('wind',58.4,-24,3.0,fi=.6,fo=1);put('wind',81,-26,4.3,fi=.6,fo=1)
for t,l in ((5.80,-9.5),(19.64,-8),(61.30,-10),(66.70,-9),(91.72,-9)):put('boom',t,l,2.4,st=max(0,OB-.01),fo=1.4)
put('breach',6.95,-24,1.5,st=OR+1.0,fi=.4,fo=.4);put('breach',8.42,-10,3.0,st=OR,fo=2.2)
put('chain',10.15,-14,2.4,fi=.05,fo=.7);put('chain',29.11,-14,2.2,st=.5,fi=.05,fo=.6);put('chain',79.85,-20,2.4,fi=.05,fo=.8)
put('ship',14.76,-17,4.1,fi=.2,fo=.6);put('ship',40.3,-17,6.2,fi=.5,fo=1.2)
put('harbor',25.9,-23,6.9,fi=.5,fo=1);put('harbor',46.2,-18,4.8,fi=.4,fo=1);put('harbor',82.7,-23,2.8,fi=.4,fo=.8)
put('cannon',39.45,-6.5,3.2,st=max(0,OC-.005),fo=2.2);put('cannon',76.75,-10,2.2,st=max(0,OC-.005),fo=1.6)
put('breach',54.98,-6.5,4.2,st=OR,fo=2.8);put('horn',56.7,-15,4.2,fi=.05,fo=1.6);put('horn',61.3,-17,2.6,st=.2,fi=.05,fo=1.4)
put('whoosh',91.66,-21,align=True,lp=2600,rate=.85);put('horn',91.9,-20,3.4,fi=.1,fo=1.6);put('wind',91.5,-25,4,fi=.5,fo=1.5)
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
