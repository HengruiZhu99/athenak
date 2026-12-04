import numpy as np, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def cat(pat):
    rows=[np.loadtxt(f,ndmin=2) for f in sorted(glob.glob(pat))]
    a=np.vstack([r for r in rows if r.size]); _,i=np.unique(a[:,0],return_index=True); return a[i]
def one(f):
    a=np.loadtxt(f); _,i=np.unique(a[:,0],return_index=True); return a[i]
def pair(a,b):
    n=min(len(a),len(b)); a,b=a[:n],b[:n]; t=3*a[:,1]; dx=a[:,2:4]-b[:,2:4]
    D=np.hypot(dx[:,0],dx[:,1]); ph=np.unwrap(np.arctan2(dx[:,1],dx[:,0]))
    w=13; k=np.ones(w)/w  # ~0.7 M0 running mean of the frequency
    om=np.convolve(np.gradient(ph,t),k,'same'); om[:w]=np.nan; om[-w:]=np.nan
    return t,a,b,D,om
runs=[('Fixed mesh, old gauge',pair(one('data/G12-base.co0.txt'),one('data/G12-base.co1.txt')),'#d9822b',1.6),
      ('Fixed mesh, new gauge',pair(one('data/G12C.co0.txt'),one('data/G12C.co1.txt')),'#1f6fb4',1.8)]
tmax=runs[-1][1][0][-1]; print('tmax new',tmax,[r[1][0][-1] for r in runs])
fig=plt.figure(figsize=(12,6.6)); gs=fig.add_gridspec(2,2,width_ratios=[1,1.25])
ax=fig.add_subplot(gs[:,0]); a1=fig.add_subplot(gs[0,1]); a2=fig.add_subplot(gs[1,1],sharex=a1)
for lab,(t,a,b,D,om),c,lw in runs:
    m=t<=tmax
    ax.plot(a[m,2],a[m,3],color=c,lw=lw,label=lab); ax.plot(b[m,2],b[m,3],color=c,lw=lw,alpha=.55)
    a1.plot(t[m],D[m],color=c,lw=lw); a2.plot(t[m],om[m],color=c,lw=lw)
ax.set_aspect('equal'); ax.set_xlabel('x (compact units)'); ax.set_ylabel('y (compact units)')
ax.set_title('Puncture tracks (second hole lighter)',loc='left',fontsize=11)
ax.legend(frameon=False,fontsize=9.5,loc='center')
a1.set_title('Coordinate separation',loc='left',fontsize=11); a2.set_title('Orbital frequency (0.7 M₀ running mean)',loc='left',fontsize=11)
a2.set_xlabel('t / M₀'); a1.set_ylabel('compact units'); a2.set_ylabel('rad per M₀')
for x in (ax,a1,a2):
    x.grid(True,color='#e6e6e6',lw=.6); x.set_axisbelow(True)
    for s in ('top','right'): x.spines[s].set_visible(False)
fig.suptitle('Quasi-circular binary, N12: trajectories with the old and new gauge blend',x=.02,ha='left',fontsize=13)
fig.tight_layout(rect=(0,0,1,.96)); fig.savefig('trajectory_old_new.png',dpi=160)

names=['comp-max','clock-max','alpha-1','beta-null','chiQ-1','P+3','Theta','detg-1','trA','reg-Lam','reg-A','pole-chi','pole-P','pole-Th','pole-Lam','pole-A','pole-alp']
def sc(f):
    a=np.loadtxt(f); _,i=np.unique(a[:,0],return_index=True); return a[i]
S=[('Fixed mesh, old gauge',sc('data/G12-base.scri.hst'),'#d9822b'),('Fixed mesh, new gauge',sc('data/G12C.scri.hst'),'#1f6fb4')]
fig,axs=plt.subplots(5,4,figsize=(14,13),sharex=True)
for k,(nm,x) in enumerate(zip(names,axs.flat)):
    for lab,a,c in S:
        m=(3*a[:,0]<=tmax)&(a[:,2+k]>0)
        x.semilogy(3*a[m,0],a[m,2+k],color=c,lw=1.5,label=lab)
    x.set_title(nm,loc='left',fontsize=10.5); x.grid(True,color='#e6e6e6',lw=.6); x.set_axisbelow(True)
    for s in ('top','right'): x.spines[s].set_visible(False)
    print(nm,' '.join('%s max(t>3) %.1e'%(lab[:14],a[(3*a[:,0]>3)&(3*a[:,0]<=tmax),2+k].max()) for lab,a,c in S))
for x in axs.flat[len(names):]: x.axis('off')
for x in axs[3,1:]: x.tick_params(labelbottom=True); x.set_xlabel('t / M₀')
axs[4,0].set_xlabel('t / M₀')
h,l=axs[0,0].get_legend_handles_labels(); axs.flat[18].legend(h,l,frameon=False,fontsize=11,loc='center')
fig.suptitle('Quasi-circular binary, N12: scri compatibility defects (max over scri nodes and stages per output interval)',x=.02,ha='left',fontsize=13)
fig.tight_layout(rect=(0,0,1,.97)); fig.savefig('scri_old_new.png',dpi=150)
