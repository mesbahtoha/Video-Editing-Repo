import sys;sys.path.insert(0,'scripts')
import json,cv2,numpy as np,subprocess,functools,os
from shots import SH,END,CO,IMP,WHIP,HIT
import thx
cv2.setNumThreads(1)
W,H,FPS=1080,1920,30
tl=json.load(open('work/tl.json'));CAPS=tl['caps'];SCH=thx.sched()
N=round(END*FPS)
ST=[round(s[0]*FPS) for s in SH]+[N]
rng=np.random.default_rng(1453)
# ---- static fields
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rv=np.sqrt(((xx-W/2)/(W*.80))**2+((yy-H*.47)/(H*.66))**2)
VIG=(1-.72*np.clip((rv-.42)/.75,0,1)**1.7).astype(np.float32)[...,None]
GR=[cv2.GaussianBlur(rng.normal(size=(H+128,W+128)).astype(np.float32),(0,0),.75)*5.2 for _ in range(3)]
def fbm(h,w,seed):
    r=np.random.default_rng(seed);o=np.zeros((h,w),np.float32)
    for k,a in ((3,1),(6,.55),(12,.3),(24,.16)):
        n=r.random((k,k)).astype(np.float32);n=np.pad(n,((0,1),(0,1)),mode='wrap');o+=a*cv2.resize(n,(w,h),interpolation=cv2.INTER_CUBIC)
    o-=o.min();return o/o.max()
FM=np.clip((np.sqrt(((xx-540)/400)**2+((yy-800)/620)**2)-.85)/.3,0,1)[...,None]   # keep embers off the face
SM=fbm(640,640,5);FL=fbm(256,256,9)
# ---- impacts (time, shake px, flash)
DIS=6
def shake(t):
    x=y=r=fl=0.
    for a,A,F in IMP:
        d=t-a
        if 0<=d<.9:
            e=np.exp(-d*6.5)*A;x+=e*np.sin(d*71+a);y+=e*np.sin(d*83+1.3+a);r+=e*.018*np.sin(d*59+a);fl+=F*np.exp(-d*15)
    return x,y,r,fl
@functools.lru_cache(4)
def wide(n): return cv2.imread(f'assets/wide_{n:02d}.png')
@functools.lru_cache(2)
def wideblur(n):
    a=cv2.resize(wide(n),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA);return cv2.GaussianBlur(a,(0,0),7)
FC={i:np.load(f'work/facec{i}.npy') for i in (1,2,3)}
def sc(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def scene(s,p,t):
    card=s[1]=='CARD';n,a,b=(s[2],s[3],s[4]) if card else (s[1],s[2],s[3])
    im=wideblur(n) if card else wide(n);ih,iw=im.shape[:2]
    q=p;h=a[2]*(b[2]/a[2])**q;cx=a[0]+(b[0]-a[0])*q;cy=a[1]+(b[1]-a[1])*q
    sx,sy,r,_=shake(t);mg=.985 if not card else .97
    hh=h*ih*mg;ww=hh*W/H;k=hh/H
    if abs(sx)+abs(sy)>.3: hh*=.965;ww*=.965;k*=.965
    X=np.clip(cx*iw,ww/2+iw*.006,iw-ww/2-iw*.006)+sx*k;Y=np.clip(cy*ih,hh/2+ih*.006,ih-hh/2-ih*.006)+sy*k
    c,sn=np.cos(np.radians(r))*k,np.sin(np.radians(r))*k
    M=np.array([[c,-sn,X-c*W/2+sn*H/2],[sn,c,Y-sn*W/2-c*H/2]],np.float32)
    f=cv2.warpAffine(im,M,(W,H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    if card: 
        return f*np.array([.26,.31,.38],np.float32)
    if k<.75: f+=.45*(f-cv2.GaussianBlur(f,(0,0),1.6))
    # living fire: warm bright regions breathe with travelling noise
    g=cv2.resize(f,(W//4,H//4),interpolation=cv2.INTER_AREA)
    warm=np.clip((g[...,2]-g[...,0]-60)/90,0,1)*np.clip((g[...,2]-150)/70,0,1);warm=cv2.GaussianBlur(warm,(0,0),3)
    nz=np.roll(FL,(-int(t*140)%256,int(t*37)%256),(0,1));nz=cv2.resize(np.tile(nz,(2,1))[:480,:],(W//4,H//4))
    fk=1+warm*(.34*(nz-.45)+.07*np.sin(t*17)+.05*np.sin(t*29+1))
    f*=cv2.resize(fk.astype(np.float32),(W,H))[...,None]
    f=np.clip(f,0,None);f*=1.0+.05
    f=f*np.array([.95,1.0,1.03],np.float32)
    # drifting smoke
    A=np.roll(SM,(int(t*13)%640,-int(t*46)%640),(0,1));B=np.roll(SM[::-1,::-1],(-int(t*9)%640,-int(t*71)%640),(0,1))
    m=np.clip(A*B*2.4-.72,0,1);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_LINEAR)*(.25+.75*np.clip((yy/H-.15)/.7,0,1))
    f+=(np.array([62,74,86],np.float32)*(1-f/300).clip(0,1))*(m[...,None]*.62)
    return f
def curve():
    x=np.arange(256)/255.
    y=np.clip((x-.045)/.955,0,1);y=y+.62*(y*y*(3-2*y)-y);y=y**1.10;y=np.where(y>.62,.62+(1-np.exp(-(y-.62)/.30))*.30,y)
    return y
CUR=(curve()*255).astype(np.float32)
BG=cv2.GaussianBlur(cv2.resize(cv2.imread('assets/bg_raw.png'),(1296,2304),interpolation=cv2.INTER_LANCZOS4),(0,0),2.2).astype(np.float32)   # camp plate, lens softness
def plate(t,z,dx,dy):
    """camp background: slower zoom than the speaker (parallax), slow drift, breathing fire light, drifting smoke"""
    k=1296/W/1.06/(1+(z-1)*.45);ww,hh=W*k,H*k
    X=np.clip(630+7*np.sin(t*.21)-dx*.25,ww/2,1296-ww/2);Y=np.clip(1105+5*np.sin(t*.17)-dy*.25,hh/2,2304-hh/2)
    b=cv2.warpAffine(BG,np.array([[k,0,X-ww/2],[0,k,Y-hh/2]],np.float32),(W,H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    warm=np.clip((b[...,2]-b[...,0]-50)/110,0,1);fk=.92+.10*np.sin(t*9.1)*np.sin(t*5.3+1)+.05*np.sin(t*21)
    b=b*(1+warm*(fk-1+.12))[...,None]*1.18
    A=np.roll(SM,(int(t*8)%640,-int(t*30)%640),(0,1));m=cv2.resize(np.clip(A*1.5-.62,0,1),(W,H))*np.clip(1-np.abs(yy/H-.42)/.34,0,1)
    return b+np.array([26,34,46],np.float32)*m[...,None]
GAIN={3:.665}      # clip 3 was exposed about 1.5x brighter; match its skin to clips 1-2
def th(n,fr,s,p,t):
    c,x=SCH[(n,fr)];k=min(int(x*30),len(FC[c])-1)
    im=cv2.imread(f'work/thf/{c}_{k}.png',-1)
    ih,iw=im.shape[:2];z=s[2]+(s[3]-s[2])*sc(p) if s[3]-s[2]>.04 else s[2]+(s[3]-s[2])*p
    z=max(z,1.0)*1.005;fc=FC[c][k];sx,sy,r,_=shake(t)
    if abs(sx)+abs(sy)>.3:z=max(z,1.03)
    k2=iw/W/z;ww,hh=W*k2,H*k2
    X=np.clip(fc[0],ww/2,iw-ww/2);ey=fc[1]                    # face centred, eyes pinned at the same height
    Y=np.clip(ey+(.5-.345)*hh,hh/2,ih-hh/2);X=np.clip(X+sx*k2*.6,ww/2,iw-ww/2);Y=np.clip(Y+sy*k2*.6,hh/2,ih-hh/2)
    M=np.array([[k2,0,X-ww/2],[0,k2,Y-hh/2]],np.float32)
    f=cv2.warpAffine(im,M,(W,H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    al=np.clip(f[...,3]/255,0,1)[...,None];f=np.clip(f[...,:3],0,255)*GAIN.get(c,1.)
    my=((fc[1]+.68*(fc[2]-fc[1]))-(Y-hh/2))/k2;mx=(fc[0]-(X-ww/2))/k2
    f+=(.5-.38*np.exp(-((xx-mx)/(190*z))**2-((yy-my)/(110*z))**2))[...,None]*(f-cv2.GaussianBlur(f,(0,0),2.0));f=np.clip(f,0,255)
    # ---- pink room light -> neutral umber (shirt + skin edge), then the dark oil-painting curve
    L=(f@np.array([.114,.587,.299],np.float32))[...,None]
    pk=np.clip((np.minimum(f[...,0],f[...,2])-f[...,1])/34,0,1)[...,None]
    f=f*(1-.60*pk)+(L*np.array([.70,.93,1.16],np.float32))*(.60*pk)
    # the lips keep their own colour
    L=(f@np.array([.114,.587,.299],np.float32));Lc=cv2.LUT(np.clip(L,0,255).astype(np.uint8),CUR)
    Lc=Lc*.66+np.clip(L*.93,0,215)*.34
    f=f*((Lc+1)/(L+1))[...,None];l=(Lc/255)[...,None]
    # sodium-yellow room light on skin -> natural warm tan
    yl=np.clip((f[...,1]-f[...,0]*1.25-12)/45,0,1)*np.clip(1-(f[...,2]-f[...,1]*1.12)/40,0,1);yl=yl[...,None]
    f=f*(1+yl*np.array([.30,-.085,.03],np.float32))
    fy0=((fc[1]+.2*(fc[2]-fc[1]))-(Y-hh/2))/k2;jaw=(fc[2]-(Y-hh/2))/k2
    f*=(1-.46*np.clip((yy-jaw+20)/170,0,1))[...,None]          # shirt sits back, face stays the brightest thing
    mid=4*l*(1-l);f*=.97+mid*np.array([-.10,-.01,.05],np.float32)
    f+=(1-l)**3*np.array([1,3,6],np.float32)
    fx=mx
    e=np.sqrt(((xx-fx)/(470*z))**2+((yy-(fy0+260*z))/(820*z))**2);f*=(1.03-.45*np.clip((e-.75)/.85,0,1)**1.25)[...,None]
    # ---- composite: fire light wraps the edge, warm rim from the torch side
    b=plate(t,z,X-iw/2,Y-ih/2)
    a4=cv2.resize(al,(W//4,H//4),interpolation=cv2.INTER_AREA);b4=cv2.resize(b,(W//4,H//4),interpolation=cv2.INTER_AREA)
    wr=cv2.resize(cv2.GaussianBlur(b4*(1-a4[...,None]),(0,0),7),(W,H));edge=np.clip(1-cv2.resize(cv2.GaussianBlur(a4,(0,0),4),(W,H)),0,1)[...,None]
    sd=np.clip((fx-xx)/(260*z),0,1)[...,None]
    f=f+wr*edge*.9+np.array([14,46,92],np.float32)*(edge**1.5)*sd*(l*.8+.2)*(.9+.12*np.sin(t*9.1)*np.sin(t*5.3+1))
    sh=cv2.resize(cv2.GaussianBlur(a4,(0,0),16),(W,H))[...,None];b=b*(1-.35*sh)            # contact shade behind the shoulders
    return f*al+b*(1-al)
# ---- embers & dust
E=rng.random((150,8)).astype(np.float32)
def embers(t,amt,dust):
    h,w=H//2,W//2;o=np.zeros((h,w,3),np.float32);sh=[]
    for i in range(int(len(E)*amt)):
        a=E[i];v=.07+.17*a[0];life=(a[1]+t*v)%1.0;y=(1.04-life*1.1)*h;x=((a[2]+.05*np.sin(t*(1+2*a[3])+a[4]*6.3)+.10*life*(a[5]-.3))%1)*w
        fl=.55+.45*np.sin(t*(7+9*a[6])+a[7]*6.3);b=np.sin(np.pi*min(life*1.02,1))*fl;R=.8+2.0*a[5]**3
        if dust and i%3==0: col=(120,165,190);b*=.34;R*=1.5
        else: col=(40,135,255)
        if b<=.02:continue
        cv2.circle(o,(int(x*16),int(y*16)),int(R*16),tuple(float(q*b) for q in col),-1,cv2.LINE_AA,4)
    g=cv2.GaussianBlur(o,(0,0),1.0)*1.1+cv2.GaussianBlur(o,(0,0),6)*2.6
    return cv2.resize(g,(W,H),interpolation=cv2.INTER_LINEAR)
@functools.lru_cache(64)
def rgba(fn): return cv2.imread(fn,-1)
def over(f,sp,x,y,al=1.,sc_=1.):
    h,w=sp.shape[:2]
    a=sp.astype(np.float32);a[...,:3]*=a[...,3:]/255
    if abs(sc_-1)>.002:
        M=np.array([[sc_,0,(1-sc_)*w/2],[0,sc_,(1-sc_)*h/2]],np.float32);a=cv2.warpAffine(a,M,(w,h),flags=cv2.INTER_LINEAR)
    r=f[y:y+h,x:x+w];r*=1-a[...,3:]/255*al;r+=a[...,:3]*al
def base(n,fr):
    s=SH[n];a,b=ST[n],ST[n+1];p=(fr-a)/max(1,b-a);t=fr/FPS
    if s[1]=='TH':return th(n,fr,s,p,t)
    return scene(s,p,t)
def hblur(f,k,dirv=0):
    k=int(k)|1
    if k<3:return f
    s=cv2.resize(f,(W//2,H//2),interpolation=cv2.INTER_AREA);s=cv2.blur(s,(k,1) if dirv==0 else (1,k));s=cv2.blur(s,(k//2|1,1) if dirv==0 else (1,k//2|1));return cv2.resize(s,(W,H))
def frame(fr):
    t=fr/FPS;n=next(i for i in range(len(SH)) if ST[i]<=fr<ST[i+1]);f=base(n,fr);d=fr-ST[n];s=SH[n]
    th_=s[1]=='TH'
    if n and s[0] in WHIP and d<5:                       # whip pan in
        q=1-(d+.5)/5;f=np.roll(f,int(W*.55*q**2),1);f=hblur(f,190*q**1.4)
    elif n and d<DIS and not th_ and SH[n-1][1]!='TH' and s[1]!='CARD' and SH[n-1][1]!='CARD' and s[0] not in HIT:
        g=base(n-1,fr) ;q=sc((d+1)/(DIS+1));f=g*(1-q)+f*q   # dissolve (previous move keeps going)
    elif n and d<4 and (s[1]=='CARD' or s[0] in HIT):
        q=1-(d+.5)/4;M=cv2.getRotationMatrix2D((W/2,H/2),0,1+.16*q*q);f=cv2.warpAffine(f,M,(W,H));f=hblur(f,46*q,1)
    if n+1<len(SH) and SH[n+1][0] in WHIP and ST[n+1]-fr<=4:  # whip out
        q=1-(ST[n+1]-fr-.5)/4;f=np.roll(f,-int(W*.30*q**2),1);f=hblur(f,150*q**1.4)
    f*=VIG
    f+=(FM if th_ else 1.)*embers(t,.42 if th_ else (1. if s[1] in ('CARD',1,6) else .72),not th_)*(.55 if th_ else 1.)
    fl=shake(t)[3]
    if fl>.004:f+=(np.array([120,190,255],np.float32)-f*.3)*fl
    g=GR[fr%3];r=np.random.default_rng(fr);y,x=r.integers(0,128,2);f+=g[y:y+H,x:x+W][...,None]*(1.0 if not th_ else .85)
    for k,(a,b,B,S,st,y0) in enumerate(CO):
        q=fr-round(a*FPS)
        if 0<=q<round((b-a)*FPS):
            if st!='card':
                h=np.exp(-((yy-(y0+300))/235)**2)[...,None];f*=1-.60*h*sc(q/8)*sc((round((b-a)*FPS)-q)/6)
            sp=rgba(f'work/co/{k}_{q}.png');over(f,sp,0,y0)
    for k,c in enumerate(CAPS):
        a=c[0][1];b=c[-1]
        if a<=t<b:
            ws=c[:-1];w=max([i for i in range(len(ws)) if ws[i][1]<=t+1e-6] or [0]);d=(t-a)*FPS
            q=min(1,(d+1)/4);over(f,rgba(f'work/cap/{k}_{w}.png'),0,1300,q,.86+.14*(1-(1-q)**3)+(.03*np.sin(np.pi*min(1,d/7)) if d<7 else 0))
            break
    if t>END-.9:f*=max(0,(END-t-1/FPS)/.9)
    return np.clip(f,0,255).astype(np.uint8)
if __name__=='__main__':
    if sys.argv[1]=='still':
        for v in sys.argv[2:]:cv2.imwrite(f'work/st_{v}.jpg',frame(int(float(v)*FPS)),[1,93])
    else:
        a,b=int(sys.argv[1]),int(sys.argv[2])
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-threads','1','-preset','ultrafast','-crf','7','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',f'work/parts/{a:05d}.mp4'],stdin=subprocess.PIPE)
        for fr in range(a,b):p.stdin.write(frame(fr).tobytes())
        p.stdin.close();print(a,b,p.wait(),flush=True)
