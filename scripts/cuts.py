"""split points for ctc.py: quietest spot near every ~13 s"""
import soundfile as sf,numpy as np
from scipy.ndimage import uniform_filter1d
def cuts(i,T=13.,R=2.5):
    x,sr=sf.read(f'work/a{i}.wav');e=uniform_filter1d(x**2,int(.3*sr));D=len(x)/sr;C=[0.]
    while D-C[-1]>T+R+1:
        a,b=int((C[-1]+T-R)*sr),int((C[-1]+T+R)*sr);C.append(round((a+int(e[a:b].argmin()))/sr,2))
    return C+[round(D,2)]
