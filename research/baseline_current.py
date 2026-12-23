"""The previous design (3 s windows, noise-floor scaling) on the same splits as finetune.py.
Run: python research/baseline_current.py \"path/to/Aeris Personal Recordings\" """
import sys,glob,os,numpy as np,torch,torch.nn as nn
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','host'))
from aeris.models import make
from aeris.preprocess import select,hampel,windows
from aeris.profile import noise_floor
L=["quiet","walking","clapping","squatting","jumping"];T=[];
for p in sorted(glob.glob(os.path.join(sys.argv[1],'*.csv'))):
    n=os.path.basename(p)[:-4].split('_');d=np.loadtxt(p,delimiter=',',skiprows=1)
    T.append((L.index(n[-2]),int(int(n[-1])>1797075000000),hampel(select(d[:,2:]))))
lab=np.array([t[0] for t in T]);ses=np.array([t[1] for t in T]);ids=np.arange(len(T))
order=np.random.RandomState(3).permutation(len(T));fold=np.empty(len(T),int)
for c in range(5): fold[order[lab[order]==c]]=np.arange((lab==c).sum())%5
for name,splits in [('five_fold',[(ids[fold!=k],ids[fold==k]) for k in range(5)]),('across',[(ids[ses==s],ids[ses!=s]) for s in (0,1)])]:
    W,K=[],[]
    for tr,te in splits:
        torch.manual_seed(0);np.random.seed(0)
        nf=noise_floor(np.concatenate([T[i][2] for i in tr if T[i][0]==0]))
        def prep(i):
            w=windows(T[i][2]/nf).astype(np.float32);return w-w.mean(1,keepdims=True)
        X=np.concatenate([prep(i) for i in tr]);y=np.concatenate([[T[i][0]]*len(prep(i)) for i in tr])
        g=X.std();X=torch.from_numpy(X[:,::2]/g);y=torch.from_numpy(y)
        m=make('cnn1d',53,5);o=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2)
        ce=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(5*np.bincount(y.numpy())),dtype=torch.float32))
        for ep in range(25):
            m.train();p=torch.randperm(len(y))
            for k in range(0,len(y)-31,32):
                i=p[k:k+32];x=X[i]*(1+.1*torch.randn(len(i),1,53))+.05*torch.randn_like(X[i]);o.zero_grad();ce(m(x),y[i]).backward();o.step()
        m.eval()
        with torch.no_grad():
            for i in te:
                pr=m(torch.from_numpy(prep(i)[:,::2]/g)).softmax(1).numpy();W+=list(pr.argmax(1)==T[i][0]);K.append(pr.mean(0).argmax()==T[i][0])
    print(name,'window',np.mean(W),'take',np.mean(K),len(W),flush=True)
