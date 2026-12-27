import onnxruntime as ort,numpy as np,soundfile as sf,pickle,time
d='models/omni/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12/'
o=ort.SessionOptions();o.intra_op_num_threads=3
s=ort.InferenceSession(d+'model.int8.onnx',o,providers=['CPUExecutionProvider'])
print([(i.name,i.shape,i.type) for i in s.get_inputs()],[(i.name,i.shape) for i in s.get_outputs()])
tok={}
for l in open(d+'tokens.txt',encoding='utf8'):
    a=l.rstrip('\n').rsplit(' ',1);tok[int(a[1])]=a[0] if a[0] else ' '
R={}
for i in (1,2,3,4,5,6):
    x,sr=sf.read(f'work/a{i}.wav',dtype='float32');t=time.time()
    cuts={1:[0,14.05,30.33],2:[0,13.5,24.58],3:[0,11.6,21.7,35.55],4:[0,14.7,28.95,40.85,47.56],5:[0,10.3,19.36],6:[0,12.85,23.31]}[i];P=[]
    for a,b in zip(cuts,cuts[1:]):
        y=x[int(a*sr):int(b*sr)];y=(y-y.mean())/(y.std()+1e-7)
        z=s.run(None,{s.get_inputs()[0].name:y[None]})[0][0];z=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
        P.append((a,b,z.astype(np.float32)));ids=z.argmax(1);txt=''.join(tok[k] for j,k in enumerate(ids) if (j==0 or k!=ids[j-1]) and k!=0)
        print(i,a,b,z.shape,round(time.time()-t),txt,flush=True)
    R[i]=P
pickle.dump((tok,R),open('work/ctc.pkl','wb'))
