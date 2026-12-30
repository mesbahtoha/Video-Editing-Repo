"""iris gaze per output frame: vertical/horizontal iris offset against each clip's own 'on lens' median; prints off-lens runs that are not blinks"""
import sys;sys.path.insert(0,'scripts')
import json,numpy as np
from script_data import SPEED
tl=json.load(open('work/tl.json'));S=tl['segs'];Q={}
for i in (1,2,3):
    z=np.load(f'work/face{i}.npz');L=z['L'][...,:2];B=z['B'];n=list(z['names'])
    def eye(a,b,top,bot,ir):
        w=L[:,b]-L[:,a];W=np.hypot(*w.T);u=w/W[:,None];v=np.stack([-u[:,1],u[:,0]],1);c=(L[:,a]+L[:,b])/2;d=L[:,ir]-c
        return (d*u).sum(1)/W,(d*v).sum(1)/W,((L[:,bot]-L[:,top])*v).sum(1)/W
    r=eye(33,133,159,145,468);l=eye(362,263,386,374,473);h=(r[0]+l[0])/2;v=(r[1]+l[1])/2;o=(r[2]+l[2])/2
    M=z['M'];yaw=np.degrees(np.arctan2(M[:,0,2],M[:,2,2]));pit=np.degrees(np.arcsin(-M[:,1,2]))
    bl=o<.6*np.median(o);Q[i]=dict(h=h-np.median(h[~bl]),v=v-np.median(v[~bl]),o=o/np.median(o),bl=bl,yaw=yaw-np.median(yaw),pit=pit-np.median(pit))
N=int(tl['dur']*30);R=np.zeros((N,6))
for k in range(N):
    t=k/30;s=next(s for s in S if s[3]<=t<s[4]+1e-9);q=Q[s[0]];f=min(int((s[1]+(t-s[3])*SPEED)*30),len(q['h'])-1);R[k]=[q[c][f] for c in('h','v','o','bl','yaw','pit')]
np.save('work/gazeq.npy',R)
if __name__=='__main__':
    ok=R[:,3]==0;print('spread h %.3f v %.3f'%(R[ok,0].std(),R[ok,1].std()))
    off=(np.abs(R[:,0])>.045)|(np.abs(R[:,1])>.05)|(R[:,2]<.72)
    on=None
    for k in range(N+1):
        x=k<N and off[k]
        if x and on is None:on=k
        if not x and on is not None:
            if k-on>=7:print('%.1f-%.1f(%.2f,%.2f,%.1f)'%(on/30,k/30,*np.median(R[on:k,:3],0)),end=' ')
            on=None
