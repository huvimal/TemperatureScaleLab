import numpy as np
from common import *

def nll(y,p):return float(-np.mean(y*np.log(np.clip(p,1e-9,1))+(1-y)*np.log(np.clip(1-p,1e-9,1))))
def ece(y,p):
    result=0
    for lo in np.linspace(0,.9,10):
        mask=(p>=lo)&(p<lo+.1 if lo<.9 else p<=1)
        if mask.any():result+=mask.mean()*abs(float(p[mask].mean()-y[mask].mean()))
    return float(result)
def run():
    x,y,vx,vy,tx,ty=classification(42);w=fit(x,y)
    def logits(z):return 3*np.c_[np.ones(len(z)),z]@w
    temps=np.linspace(.25,5,40);selected=float(min(temps,key=lambda t:nll(vy,sigmoid(logits(vx)/t))))
    raw=sigmoid(logits(tx));scaled=sigmoid(logits(tx)/selected)
    return {'selected_temperature':selected,'uncalibrated':{'nll':nll(ty,raw),'ece_10bins':ece(ty,raw)},
            'temperature_scaled':{'nll':nll(ty,scaled),'ece_10bins':ece(ty,scaled)},
            'checks':[check(np.array_equal(raw>=.5,scaled>=.5),'Positive temperature preserves binary decisions'),check(nll(np.array([1.]),np.array([1.]))==0,'Perfect probability has zero NLL')],
            'scope':'Synthetic binary classifier with intentionally amplified logits. Temperature fitted on separate calibration labels; ECE depends on fixed bins.'}
