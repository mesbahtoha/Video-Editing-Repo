import cv2,numpy as np
g=cv2.imread('raw/grid.jpg');G=g.max(2).astype(float)
print('dark rows',[y for y in range(1152) if np.percentile(G[y],90)<45][:400:12])
c=G[:250].mean(0);print('cols',[(x,round(c[x])) for x in range(424,442)])
rows=(G[:,20:410].mean(1))
e=[y for y in range(1,1152) if (rows[y]<18)!=(rows[y-1]<18)];print('edges',e)
for y0 in (246,282,534,570,822,858,1110): print(y0,[round(v) for v in rows[y0:y0+12]])
