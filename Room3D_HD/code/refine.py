from train import *
def split(src,dst,add):
    params,aff,poses=load(src)
    g=T(np.load(D/(src+'_grad.npy')))
    wt=g[:,0]/(g[:,1]+8.)**.63
    keep=(params[3].sigmoid()>.04)&torch.isfinite(wt)
    w=params[1].exp()
    score=wt*keep*(w.max(-1).values>.004)
    take=torch.topk(score,min(add,int((score>0).sum()))).indices
    keep[take]=False
    p=Rquat(params[2][take]);s=w[take]
    k=s.argmax(1)
    shift=(p*s[:,None,:])[torch.arange(len(k)),:,k]*.57
    params[1][take,k]-=.39
    params[1][take]-=.09
    out=[torch.cat([a[keep],a[take],a[take]],0) for a in params]
    out[0][-len(k):]+=shift;out[0][-2*len(k):-len(k)]-=shift
    print('prune and split',len(w),'to',len(out[0]),flush=True)
    archive(dst,out,aff,poses)
if __name__=='__main__':split(sys.argv[1],sys.argv[2],int(sys.argv[3]))
