"""Fit a minimum-Fisher action readout to return-verified interventions, then check the actual policy."""
from _bootstrap import ROOT
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext
    def threadpool_limits(*,limits):return nullcontext()
import torch

from agent.forecast_actor import forecast_batch


@torch.no_grad()
def occupancy_metric(model,frames,ridge):
    if not frames or ridge<=0:raise ValueError('The transfer metric needs independent public frames and positive damping')
    d=model.projection.weight.numel();metric=np.eye(d,dtype=np.float64)*ridge
    for i in range(0,len(frames),64):
        x,m=forecast_batch(frames[i:i+64]);logits,_,phi,_=model.components(x,m)
        pi=(logits/.85).softmax(1)
        center=(pi[:,:,None]*phi).sum(1,keepdim=True)
        weighted=((phi-center)*pi.sqrt()[:,:,None]).numpy()[m.numpy()].astype(np.float64)
        metric+=weighted.T@weighted/len(frames)
    return metric


@torch.no_grad()
def fit_constraints(model,trajectory,paired,background,spec):
    """Record one comparison per rival of an observed trajectory, and per paired action return.

    The optimization changes only the linear output weights on a shared deep action representation.
    Comparisons that were already satisfied still constrain the update. This keeps previously
    correct moves on the witnessed path. Physically identical encodings can be tied.
    """
    frames=[f for f,_ in trajectory]+[f for f,_,_,_ in paired]
    if not frames:return dict(constraints=0,changed_norm=0.,max_violation=0.,objective=0.)
    x,mask=forecast_batch(frames);logits,_,basis,_=model.components(x,mask)
    scores=logits.numpy();phi=basis.numpy();differences=[];bounds=[];equivalent=0
    def add(i,good,other,margin):
        nonlocal equivalent
        direction=phi[i,good]-phi[i,other]
        if float(direction@direction)<1e-13:
            equivalent+=1;return
        differences.append(direction);bounds.append(margin-(scores[i,good]-scores[i,other]))
    for i,(f,choice) in enumerate(trajectory):
        for j in range(len(f)):
            if j!=choice:add(i,choice,j,spec['trajectory_margin'])
    for i,(_,good,other,advantage) in enumerate(paired,len(trajectory)):
        add(i,good,other,min(float(advantage),1.)*spec['pair_margin'])
    if not differences:return dict(constraints=0,equivalent=equivalent,changed_norm=0.,max_violation=0.,objective=0.)
    y=np.asarray(bounds,dtype=np.float64);d=np.asarray(differences,dtype=np.float64)
    with threadpool_limits(limits=1):
        fisher=occupancy_metric(model,background,spec['fisher_damping'])
        transform=cho_solve(cho_factor(fisher,lower=True,check_finite=False),d.T,check_finite=False)
        gram=d@transform
        def dual(lam):
            value=gram@lam
            return .5*float(lam@value)-float(y@lam),value-y
        solution=minimize(dual,np.zeros(len(y)),jac=True,method='L-BFGS-B',
                          bounds=[(0.,spec['dual_cap'])]*len(y),
                          options={'maxiter':300,'ftol':1e-12,'gtol':1e-7,'maxls':35})
        change=transform@solution.x
        residual=y-d@change
        objective=float(change@fisher@change)
    if not np.isfinite(change).all():raise FloatingPointError('Nonfinite policy projection')
    model.projection.weight.add_(torch.from_numpy(change.astype(np.float32)).reshape_as(model.projection.weight))
    return dict(constraints=len(y),equivalent=equivalent,changed_norm=float(np.linalg.norm(change)),
                max_violation=float(max(0.,residual.max())),objective=objective,
                solved_fraction=float(np.mean(residual<.002)),dual_iterations=solution.nit)
