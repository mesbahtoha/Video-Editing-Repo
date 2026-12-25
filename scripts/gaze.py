import cv2,sys,numpy as np,json,mediapipe as mp
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as V
for i in [int(sys.argv[1])]:
    o=V.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path='models/face_landmarker.task'),output_face_blendshapes=True,output_facial_transformation_matrixes=True,running_mode=V.RunningMode.VIDEO)
    d=V.FaceLandmarker.create_from_options(o)
    c=cv2.VideoCapture(f'raw/c{i}.mp4'); fps=c.get(cv2.CAP_PROP_FPS); n=0; L=[];B=[];M=[]
    while True:
        ok,f=c.read()
        if not ok: break
        if n==0: print(i,f.shape,fps)
        r=d.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(f,cv2.COLOR_BGR2RGB)),int(n*1000/fps)); n+=1
        if not r.face_landmarks: L.append(np.full((478,3),np.nan));B.append([np.nan]*52);M.append(np.full((4,4),np.nan));continue
        L.append([[p.x*f.shape[1],p.y*f.shape[0],p.z*f.shape[1]] for p in r.face_landmarks[0]]);B.append([b.score for b in r.face_blendshapes[0]]);names=[b.category_name for b in r.face_blendshapes[0]];M.append(r.facial_transformation_matrixes[0])
    np.savez(f'work/face{i}.npz',L=np.array(L,np.float32),B=np.array(B,np.float32),M=np.array(M,np.float32),names=names,fps=fps)
    print(i,n,np.isnan(np.array(L)[:,0,0]).sum())
