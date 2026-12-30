import cv2,numpy as np,glob,sys
f=sorted(glob.glob('work/st_*.jpg'),key=lambda s:float(s[8:-4]));T=[cv2.resize(cv2.imread(x),(216,384),interpolation=cv2.INTER_AREA) for x in f]
while len(T)%8:T.append(T[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+8]) for i in range(0,len(T),8)]))
