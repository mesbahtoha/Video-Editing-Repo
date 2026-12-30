import cv2,numpy as np,mediapipe as mp,sys
sys.path.insert(0,'scripts');import thx
from mediapipe.tasks import python as P;from mediapipe.tasks.python import vision as V
D=V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path='models/face_landmarker.task')))
c=cv2.VideoCapture('out/final_osman_ghazi_reel.mp4');F={i:np.load(f'work/face{i}.npz')['L'] for i in (1,2,3)}
ap=lambda L:np.abs(L[:,13,1]-L[:,14,1])/np.abs(L[:,10,1]-L[:,152,1])
for a,b in ((0.1,1.3),(16.6,18.3),(61.6,62.7),(72.95+1.1,75.6),(80.45,81.6),(88.0,89.5),(95.9,97.6)):
    k0,k1=int(a*30),int(b*30);c.set(1,k0);m=[];src=[]
    for k in range(k0,k1):
        _,f=c.read();L=D.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(cv2.resize(f,(540,960)),4))).face_landmarks[0]
        m.append(abs(L[13].y-L[14].y)/abs(L[10].y-L[152].y));i,x=thx.src(k/30+1e-4,30,0);src.append(x*30)
    A=ap(F[i]);C=[np.corrcoef(m,np.interp(np.array(src)+g,np.arange(len(A))+.5,A))[0,1] for g in range(-6,7)];print(a,'video vs source-audio time: best offset frames',np.argmax(C)-6,'r=%.3f'%max(C),flush=True)
