"""re-transcribe the finished voice against captions + noise floor in pauses; a check, ~1 min"""
import numpy as np,soundfile as sf,json
from scipy.ndimage import uniform_filter1d
z=np.load('work/stems.npz');v=z['v'];SR=48000
tl=json.load(open('work/tl.json'))
e=20*np.log10(np.sqrt(uniform_filter1d(v.astype(float)**2,960))[::480]+1e-9)
print('voice floor (5th pct) %.0f dBFS'%np.percentile(e[:int(tl['dur']*100)],5))
s=e<-42;runs=[];on=None
for i,x in enumerate(np.append(s[:int(98.9*100)],False)):
    if x and on is None:on=i
    if not x and on is not None:
        if i-on>25:runs.append((on/100,round((i-on)/100,2)))
        on=None
print('pauses >0.25s:',runs)
