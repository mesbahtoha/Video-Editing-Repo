import sys,sherpa_onnx as s,soundfile as sf,numpy as np,subprocess,re
c=s.OfflineSpeechDenoiserConfig(model=s.OfflineSpeechDenoiserModelConfig(dpdfnet=s.OfflineSpeechDenoiserDpdfNetModelConfig(model='models/dn/dpdfnet2_48khz_hr.onnx'),num_threads=2))
d=s.OfflineSpeechDenoiser(c)
lufs=lambda f:float(re.findall(r'I:\s+(-?[\d.]+) LUFS',subprocess.run(['ffmpeg','-hide_banner','-i',f,'-af','ebur128','-f','null','-'],capture_output=True,text=True).stderr)[-1])
for i in map(int,sys.argv[1:]):
    x,sr=sf.read(f'audio/raw{i}.wav',dtype='float32');r=d.run(x,sr);y=np.array(r.samples,dtype=np.float32)
    n=min(len(x),len(y));cc=np.fft.irfft(np.fft.rfft(y[:n],2*n)*np.conj(np.fft.rfft(x[:n],2*n)));lag=int(cc.argmax());lag=lag-2*n if lag>n else lag
    if lag>0:y=y[lag:]
    y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
    sf.write(f'audio/dn{i}.wav',y,r.sample_rate)
    g=-20-lufs(f'audio/dn{i}.wav')
    af=(f"volume={g:.2f}dB,highpass=f=80,lowpass=f=15000,afftdn=nr=8:nf=-60,"
        "equalizer=f=210:t=q:w=0.9:g=2,equalizer=f=420:t=q:w=1.2:g=-1.5,equalizer=f=4200:t=q:w=1.0:g=2.5,highshelf=f=9500:g=1,"
        "deesser=i=0.35:m=0.5:f=0.5,acompressor=threshold=-22dB:ratio=3:attack=8:release=140:knee=6:makeup=2,acompressor=threshold=-14dB:ratio=2:attack=3:release=80:knee=4")
    subprocess.run(['ffmpeg','-v','error','-y','-i',f'audio/dn{i}.wav','-af',af,'-ar','48000','-c:a','pcm_f32le',f'audio/v{i}.wav'],check=True)
    print(i,r.sample_rate,'lag',lag,'gain',round(g,1),'out',lufs(f'audio/v{i}.wav'))
