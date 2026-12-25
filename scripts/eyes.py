import sys;sys.path.insert(0,'scripts')
import cv2,numpy as np
from shots import SH,END
T=[]
want=[]
for n,s in enumerate(SH):
    if s[1]=='TH':
        e=SH[n+1][0] if n+1<len(SH) else 89.75
        want+=list(range(round(s[0]*30)+2,round(e*30)-4,5))
cur=None
for k in want:
    a=k//135*135
    if a!=cur:c=cv2.VideoCapture(f'work/parts/{a:05d}.mp4');cur=a;pos=a
    while pos<k:c.grab();pos+=1
    _,f=c.read();pos+=1
    q=cv2.resize(f[610:770,250:830],(232,64));cv2.putText(q,f'{k/30:.1f}',(2,11),0,.4,(0,255,255),1);T.append(q)
while len(T)%8:T.append(np.zeros((64,232,3),np.uint8))
R=[np.hstack(T[i:i+8]) for i in range(0,len(T),8)];cv2.imwrite('work/eyes.jpg',np.vstack(R));print(len(R))
