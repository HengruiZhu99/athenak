"""Compare text histories of two unit conventions.
usage: compare.py BASE NEW [tol]. For every column the best integer length weight w is found and the
largest relative deviation of NEW from 3^w * BASE over rows that carry signal (|x| above 1e-3 of the
column maximum) is reported. Columns whose deviation exceeds tol are listed."""
import sys,glob,os
import numpy as np
base,new=sys.argv[1],sys.argv[2]; tol=float(sys.argv[3]) if len(sys.argv)>3 else 1e-9
def load(fn):
    rows=[]
    for l in open(fn,errors='replace'):
        if l.startswith('#'): continue
        try: rows.append([float(x) for x in l.split()])
        except ValueError: pass
    n=max(map(len,rows)) if rows else 0
    return np.array([r for r in rows if len(r)==n])
bad=0
for fb in sorted(glob.glob(base+'/*.hst')+glob.glob(base+'/*.txt')):
    fn=os.path.join(new,os.path.basename(fb))
    if not os.path.exists(fn): print('MISSING',fn); bad+=1; continue
    a,b=load(fb),load(fn)
    if a.shape!=b.shape: print('SHAPE',os.path.basename(fb),a.shape,b.shape); bad+=1; continue
    if a.size==0: continue
    ws=[];fails=[];worst=0
    for c in range(a.shape[1]):
        x,y=a[:,c],b[:,c]; top=np.nanmax(np.abs(x),initial=0)
        m=(np.abs(x)>1e-3*top)&(np.abs(x)>0)&np.isfinite(x)&np.isfinite(y)
        if not m.any(): ws.append('.'); continue
        errs={w:np.max(np.abs(y[m]/x[m]/3.0**w-1)) for w in range(-6,7)}
        w=min(errs,key=errs.get); ws.append(str(w)); worst=max(worst,errs[w])
        if errs[w]>tol: fails.append('col %d w=%d err=%.1e max|x|=%.1e'%(c,w,errs[w],top))
    print(f"{os.path.basename(fb):34s} rows={a.shape[0]:3d} worst={worst:.1e} w={' '.join(ws)}"[:200])
    for f in fails[:40]: print('    ',f)
    bad+=len(fails)
print('failures:',bad)
