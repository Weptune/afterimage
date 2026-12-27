# python3 check.py more.json TRACKS_FOLDER. A separate program for one ball on a string or rod: the textbook equation of a
# pendulum with two kinds of drag, fitted to the first half of the same films and asked about the second. No engine code.
import json,sys,numpy as np,re
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
rows={r['name']:r for r in json.load(open(sys.argv[1]))['rows']}
def sim(p,t):
    a,w,k,c,q=p
    s=solve_ivp(lambda _,y:[y[1],-k*np.sin(y[0])-c*y[1]-q*abs(y[1])*y[1]],(0,t[-1]),[a,w],t_eval=t,rtol=1e-8,atol=1e-9)
    return s.y[0]
out=[]
for n,r in rows.items():
    if 'failed' in r or not re.match('Pendulum|holo',n):continue
    d=json.load(open(f'{sys.argv[2]}/{n}.json'));N=min(d['n'],900);T=d['tracks'][0][:N]
    i=np.array([k for k,p in enumerate(T) if p]);xy=np.array([[T[k]['x'],T[k]['y']] for k in i],float)
    fps=d['fps'];t=(i-i[0])/fps;h=len(i)//2
    A=np.c_[2*xy[:h],np.ones(h)];cx,cy,m=np.linalg.lstsq(A,(xy[:h]**2).sum(1),rcond=None)[0];R=np.sqrt(m+cx*cx+cy*cy)
    if cy>xy[:h,1].mean():cy=xy[:h,1].min()-R
    th=np.unwrap(np.arctan2(xy[:,0]-cx,xy[:,1]-cy));best=None
    v=np.gradient(th,t);
    f=np.abs(np.fft.rfft((th-th[:h].mean())[:h]*np.hanning(h),8*h));f[:4]=0;w0=2*np.pi*f.argmax()/(8*h)*(h-1)/(t[h-1])
    for g in (1,1.08,1.2):
        x0=[cx,cy,R,th[0],v[0],(g*w0)**2,.01,.01]
        def res(x,m=h):
            try:a=sim(x[3:],t[:m])
            except Exception:return np.full(2*m,1e3)
            if len(a)<m:return np.full(2*m,1e3)
            return np.r_[x[0]+x[2]*np.sin(a)-xy[:m,0],x[1]+x[2]*np.cos(a)-xy[:m,1]]
        s=least_squares(res,x0,x_scale=np.maximum(np.abs(x0),[1,1,1,.1,.1,1,.05,.05]),loss='soft_l1',max_nfev=60)
        if best is None or s.cost<best.cost:best=s
    x=best.x;e=res(x,len(i)).reshape(2,-1);off=np.hypot(*e)[h:].mean()
    L=np.mean(r['strings']) if r.get('strings') else None
    out.append((n,off/x[2],r['learned']/L if L else None));print(n,f"specialist {100*off/x[2]:.2f}% of the length, ours {100*r['learned']/L:.2f}%" if L else (off,x[2]),r['frames'],len(i),flush=True)
for p in('Pendulum','holo'):
    s=[o for o in out if o[0].startswith(p) and o[2]];print(p,len(s),100*np.median([o[1] for o in s]),100*np.median([o[2] for o in s]))
