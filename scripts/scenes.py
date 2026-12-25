import cv2,numpy as np
C={1:.36,2:.35,3:.60,4:.45,5:.44,6:.40,7:.46,8:.495};T=[]
for n,c in C.items():
    a=cv2.imread(f'assets/wide_0{n}.png');h,w=a.shape[:2];m=int(h*.012);H=h-2*m;W=int(H*9/16);x=int(np.clip(c*w-W/2,m,w-W-m))
    o=cv2.resize(a[m:m+H,x:x+W],(1080,1920),interpolation=cv2.INTER_AREA);cv2.imwrite(f'out/scenes/scene_0{n}.png',o);T.append(cv2.resize(o,(270,480),interpolation=cv2.INTER_AREA))
cv2.imwrite('work/scenes.jpg',np.vstack([np.hstack(T[:4]),np.hstack(T[4:])]))
