import sys;sys.path.insert(0,'scripts')
import json,cv2,numpy as np
from shots import SH,END
tl=json.load(open('work/tl.json'));S=tl['segs'];caps={i:cv2.VideoCapture(f'raw/c{i}.mp4') for i in (1,2,3,4,5,6)};F={i:np.load(f'work/face{i}.npz')['L'] for i in caps}
T=[];
for n,s in enumerate(SH):
    if s[1]!='TH':continue
    e=min(SH[n+1][0] if n+1<len(SH) else tl['dur'],tl['dur']);t=s[0]+.03
    while t<e:
        o=next((o for o in S if o[3]<=t<=o[4]),S[-1]);i=o[0];k=min(int((o[1]+(t-o[3])*1.15)*caps[i].get(5)),len(F[i])-1);caps[i].set(1,k);_,f=caps[i].read()
        p=F[i][k];x0,x1=int(p[33,0])-25,int(p[263,0])+25;y=int((p[33,1]+p[263,1])/2);q=cv2.resize(f[y-40:y+40,x0:x1],(260,80));cv2.putText(q,f'{t:.1f}',(3,12),0,.42,(0,255,255),1);T.append(q);t+=.25
while len(T)%9:T.append(np.zeros((80,260,3),np.uint8))
cv2.imwrite('work/th.jpg',np.vstack([np.hstack(T[j:j+9]) for j in range(0,len(T),9)]))
c=tl['caps'];print(c[15]);print([ (w[0],round(w[1],2)) for w in c[-1][:-1]])
