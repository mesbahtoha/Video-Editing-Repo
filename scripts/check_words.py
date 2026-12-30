"""re-transcribe the FINAL mix (voice+music) to make sure no word was clipped by a cut"""
import onnxruntime as ort,numpy as np,subprocess,sys
d='models/omni/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12/'
o=ort.SessionOptions();o.intra_op_num_threads=2;s=ort.InferenceSession(d+'model.int8.onnx',o,providers=['CPUExecutionProvider'])
tok={}
for l in open(d+'tokens.txt',encoding='utf8'):
    a=l.rstrip('\n').rsplit(' ',1);tok[int(a[1])]=a[0] or ' '
x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i','out/final_osman_ghazi_reel.mp4','-ac','1','-ar','16000','-f','f32le','-'],capture_output=True).stdout,np.float32)
C=[0,15.17,27.38,42.14,54.75,64.52,77.08,91.74,99.2]
for a,b in list(zip(C,C[1:]))[int(sys.argv[1])::2]:
    y=x[int(a*16000):int(b*16000)];y=(y-y.mean())/y.std();ids=s.run(None,{s.get_inputs()[0].name:y[None].astype(np.float32)})[0][0].argmax(1)
    print(a,''.join(tok[k] for j,k in enumerate(ids) if (j==0 or k!=ids[j-1]) and k!=0),flush=True)
