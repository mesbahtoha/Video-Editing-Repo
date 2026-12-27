"""RobustVideoMatting only on the talking-head source runs -> work/matte/{clip}_{frame}.png (alpha) + work/fg (clean colour).
usage: matte.py WORKER N"""
import sys;sys.path.insert(0,'scripts')
import onnxruntime as ort,cv2,numpy as np,time,os,thx
w,nw=int(sys.argv[1]),int(sys.argv[2]);PRE=10
D={}
for (n,f),(c,x) in thx.sched().items():D.setdefault((c),set()).add(int(x*30))
R=[]
for c,s in D.items():
    s=sorted(s);a=p=s[0]
    for k in s[1:]+[10**9]:
        if k-p>12:R.append((c,a,p));a=k
        p=k
R.sort(key=lambda r:r[1]-r[2]);L=[0]*nw;M=[]
for r in R:
    j=int(np.argmin(L));L[j]+=r[2]-r[1]+PRE+8
    if j==w:M.append(r)
print(w,'frames',L,flush=True)
o=ort.SessionOptions();o.intra_op_num_threads=int(os.environ.get('T','1'));s=ort.InferenceSession('models/rvm.onnx',o,providers=['CPUExecutionProvider'])
os.makedirs('work/matte',exist_ok=True);os.makedirs('work/fg',exist_ok=True);t=time.time()
for c,a,b in M:
    if os.path.exists(f'work/matte/{c}_{b}.png') and os.path.exists(f'work/matte/{c}_{a}.png'):continue
    v=cv2.VideoCapture(f'raw/c{c}.mp4');k=0;r=[np.zeros((1,1,1,1),np.float32)]*4;a0=max(0,a-PRE)
    while k<a0:v.grab();k+=1
    while k<=b:
        ok,f=v.read()
        if not ok:break
        x=(f[:,:,::-1].astype(np.float32)/255).transpose(2,0,1)[None]
        for _ in range(4 if k==a0 else 1):
            fg,al,*r=s.run(None,dict(src=x,r1i=r[0],r2i=r[1],r3i=r[2],r4i=r[3],downsample_ratio=np.array([.35],np.float32)))
        if k>=a:
            cv2.imwrite(f'work/matte/{c}_{k}.png',(al[0,0]*255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
            cv2.imwrite(f'work/fg/{c}_{k}.jpg',(fg[0].transpose(1,2,0)[:,:,::-1]*255).clip(0,255).astype(np.uint8),[1,95])
        k+=1
    print(c,a,b,round(time.time()-t),flush=True)
