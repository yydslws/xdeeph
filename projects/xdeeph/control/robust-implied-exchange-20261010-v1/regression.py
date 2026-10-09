"""Batched OLS and convex Huber IRLS, with an OLS-residual MAD scale."""
import numpy as np
DELTA=1.345
def regress(x,y,mask=None,huber=False):
    # x: replicate x structure x feature; y: replicate x structure x target.
    if x.ndim==2:x=x[None];y=y[None]
    if mask is None:mask=np.ones(x.shape[:2],dtype=bool)
    mask=np.asarray(mask,dtype=bool);n=mask.sum(1);assert np.all(n>x.shape[2]+2)
    mu=np.sum(x*mask[:,:,None],axis=1)/n[:,None]
    sd=np.sqrt(np.sum((x-mu[:,None])**2*mask[:,:,None],axis=1)/n[:,None]);assert np.all(sd>0)
    a=np.concatenate([np.ones((*x.shape[:2],1)),(x-mu[:,None])/sd[:,None]],axis=2)
    center=np.sum(y*mask[:,:,None],axis=1)/n[:,None]
    yc=(y-center[:,None]).transpose(0,2,1)
    weights=np.broadcast_to(mask[:,None],yc.shape).astype(float).copy()
    def solve(w):
        lhs=np.einsum('bni,btn,bnj->btij',a,w,a,optimize=True)
        rhs=np.einsum('bni,btn,btn->bti',a,w,yc,optimize=True)
        return np.linalg.solve(lhs,rhs[...,None])[...,0]
    params=solve(weights);iteration=0;converged=np.ones(yc.shape[:2],dtype=bool)
    residual=yc-np.einsum('bni,bti->btn',a,params,optimize=True)
    med=np.nanmedian(np.where(mask[:,None],residual,np.nan),axis=2)
    scale=1.482602218505602*np.nanmedian(np.where(mask[:,None],abs(residual-med[:,:,None]),np.nan),axis=2)
    scale=np.maximum(scale,1e-10)
    if huber:
        for iteration in range(1,801):
            residual=yc-np.einsum('bni,bti->btn',a,params,optimize=True)
            weights=mask[:,None]*np.minimum(1.,DELTA*scale[:,:,None]/np.maximum(abs(residual),1e-30))
            updated=solve(weights)
            converged=np.max(abs(updated-params),axis=2)<=1e-9*(1+np.max(abs(params),axis=2))
            params=updated
            if converged.all():break
        assert converged.all(),('Huber IRLS did not converge',int((~converged).sum()))
    residual=yc-np.einsum('bni,bti->btn',a,params,optimize=True)
    psi=residual if not huber else np.clip(residual,-DELTA*scale[:,:,None],DELTA*scale[:,:,None])
    gradient=np.einsum('bni,btn->bti',a,psi*mask[:,None],optimize=True)/n[:,None,None]
    assert np.max(abs(gradient))<1e-7,('nonstationary fit',float(np.max(abs(gradient))))
    beta=(params[:,:,1:]/sd[:,None]).transpose(0,2,1)
    intercept=center+params[:,:,0]-np.einsum('bi,bit->bt',mu,beta)
    return beta,intercept,dict(iterations=iteration,max_stationarity_gradient=float(np.max(abs(gradient))),scale=scale.tolist(),standardized_params=params)

def retained_masks(ids,errors,draws=None):
    """Union named IDs with exactly ceil(2% original sample size) worst occurrences."""
    ids=np.asarray(ids);errors=np.asarray(errors)
    if draws is None:draws=np.arange(len(ids))[None]
    sampled=ids[draws];score=abs(errors[draws]);mask=~np.isin(sampled,['129','243','470','181'])
    k=int(np.ceil(.02*len(ids)))
    # Input split order supplies a deterministic tie rule; ranking is repeated per draw.
    top=np.argsort(-score,axis=1,kind='stable')[:,:k]
    np.put_along_axis(mask,top,False,axis=1)
    return mask

