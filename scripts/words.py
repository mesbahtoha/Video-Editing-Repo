import pickle,json
tok,R=pickle.load(open('work/ctc.pkl','rb'));W={}
for i in (1,2,3,4,5,6):
    ws=[]
    for a,b,z in R[i]:
        ids=z.argmax(1);h=(b-a)/len(ids);cur=None;pr=0
        for j,k in enumerate(ids):
            if k==0: pr=0;continue
            t=tok[k]
            if k==pr:
                if cur: cur[2]=a+(j+1)*h
                continue
            pr=k
            if t==' ':
                if cur: ws.append(cur);cur=None
                continue
            if cur is None: cur=[t,a+j*h,a+(j+1)*h]
            else: cur[0]+=t;cur[2]=a+(j+1)*h
        if cur: ws.append(cur)
    W[i]=ws;print(i,' '.join(f'{n}:{w[0]}[{w[1]:.2f}-{w[2]:.2f}]' for n,w in enumerate(ws)))
json.dump(W,open('work/words.json','w'),ensure_ascii=False)
