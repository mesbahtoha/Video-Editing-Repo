import cv2,numpy as np,glob
T=[]
for fn in sorted(glob.glob('work/parts/*.mp4')):
    a=int(fn[-9:-4])
    if a in (0,135,270,540,945):continue
    c=cv2.VideoCapture(fn);k=a
    while c.grab():
        if k%24==0:
            _,f=c.retrieve();q=cv2.resize(f,(180,320),interpolation=cv2.INTER_AREA);cv2.putText(q,f'{k/30:.1f}',(4,14),0,.45,(0,255,255),1);T.append(q)
        k+=1
while len(T)%14:T.append(np.zeros_like(T[0]))
R=[np.hstack(T[i:i+14]) for i in range(0,len(T),14)]
cv2.imwrite('work/sh1.jpg',np.vstack(R[:3]));cv2.imwrite('work/sh2.jpg',np.vstack(R[3:]));print(len(R))
