import cv2,numpy as np,ncnn,sys,time
def sr(img,nt):
    net=ncnn.Net();net.opt.num_threads=nt;net.opt.use_vulkan_compute=False;net.opt.use_fp16_packed=False;net.opt.use_fp16_storage=False;net.opt.use_fp16_arithmetic=False;net.opt.use_bf16_storage=False
    net.load_param('models/esrgan/models/realesrgan-x4plus.param');net.load_model('models/esrgan/models/realesrgan-x4plus.bin')
    h,w=img.shape[:2];T=128;P=10;out=np.zeros((h*4,w*4,3),np.float32)
    pad=cv2.copyMakeBorder(img,P,P,P,P,cv2.BORDER_REFLECT)
    for y in range(0,h,T):
        for x in range(0,w,T):
            hh,ww=min(T,h-y),min(T,w-x);t=np.ascontiguousarray((pad[y:y+hh+2*P,x:x+ww+2*P,::-1].astype(np.float32)/255).transpose(2,0,1))
            ex=net.create_extractor();ex.input('data',ncnn.Mat(t).clone());_,o=ex.extract('output')
            o=np.array(o).transpose(1,2,0)[:,:,::-1];out[y*4:(y+hh)*4,x*4:(x+ww)*4]=o[P*4:(P+hh)*4,P*4:(P+ww)*4]
    return (out.clip(0,1)*255).astype(np.uint8)
if __name__=='__main__':
    g=cv2.imread('raw/grid.jpg');tops=[0,291,579,867];bots=[249,537,825,1113]
    for n in map(int,sys.argv[1:]):
        r,c=(n-1)//2,(n-1)%2;p=g[tops[r]:bots[r],(1 if c==0 else 436):(428 if c==0 else 862)]
        cv2.imwrite(f'assets/panel_{n:02d}.png',p);t=time.time();o=sr(p,2)
        s=1920/o.shape[0]*1.12;o=cv2.resize(o,None,fx=s,fy=s,interpolation=cv2.INTER_LANCZOS4)
        b=cv2.GaussianBlur(o,(0,0),1.6);o=cv2.addWeighted(o,1.35,b,-.35,0)
        cv2.imwrite(f'assets/wide_{n:02d}.png',o);print(n,p.shape,o.shape,round(time.time()-t),flush=True)
