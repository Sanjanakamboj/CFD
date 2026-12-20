from .mesh import grid_path
from .post import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
ink='#112e44';teal='#007775';orange='#bc531c';grey='#597182';light='#dfecee'
colors={'moc':teal,'cone':orange,'lam':'#844288'}
names={'moc':'MOC','cone':'15° cone','lam':'Laminar'}
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':9,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':grey,'axes.linewidth':.65,'xtick.color':grey,'ytick.color':grey,'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'grid.color':light,'grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':8,'lines.linewidth':1.65,'savefig.dpi':230,'pdf.fonttype':42})
out=root/'figures'
def save(fig,n):
    for ext in ['pdf','png']:fig.savefig(out/(n+'.'+ext),bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def pair(sz=(7.2,3.2)):
    return plt.subplots(1,2,figsize=sz,layout='constrained')
def profile(fam):
    return np.loadtxt(root/f'contours/{fam}.csv',skiprows=1,delimiter=',').T/RT
def geom():
    data=loadj('design')
    shift=data['trials']['12']['shift']
    net=np.load(root/'contours/net.npz')
    x,r=profile('moc')
    u,v=profile('cone')
    fig,(a,b)=plt.subplots(2,1,figsize=(7.3,4.7),layout='constrained',gridspec_kw={'height_ratios':[1.12,1]})
    for ax in [a,b]:
        ax.plot(x,r,c=teal,label='MOC')
        ax.plot(u,v,c=orange,ls='--',label='15° cone')
        ax.set(xlabel='Axial distance  x / r*',ylabel='Radius  r / r*')
        ax.axhline(0,c=grey,lw=.7)
    a.set(xlim=(-6.3,68),ylim=(-.1,8.6),title='A   |   Common throat and exit area')
    a.legend(loc='upper left',ncol=2)
    for z in [net['lines']]:
        for i in np.unique(z[:,0])[::2]:
            p=z[(z[:,0]==i)&(z[:,0]<1800)]
            ii=p[:,1]+shift>0
            a.plot(p[ii,1]+shift,p[ii,2],c=teal,alpha=.34,lw=.63)
    p=net['last'];a.plot(p[:,0]+shift,p[:,1],c=ink,ls=':',lw=1.1)
    a.text(47,.9,'Terminal characteristic',color=ink,fontsize=8)
    a.text(32.5,4.65,'MOC',ha='center',color=teal,weight='bold')
    a.text(17,6.1,'15° cone',ha='right',color=orange,weight='bold')
    b.set(xlim=(-2.5,5.3),ylim=(.78,2.6),title='B   |   Throat arcs and tangent transition')
    for angle,xy,txt in [(12,(.416,1.044),(-.62,1.9)),(15,(.518,1.068),(1.15,2.22))]:
        b.annotate(str(angle)+'°',xy,xytext=txt,arrowprops=dict(arrowstyle='->',lw=.75,color=grey))
    b.axvline(0,c=grey,ls=':',lw=1)
    b.text(4.22,2.44,'MOC',color=teal,weight='bold')
    b.text(4.25,1.72,'15° cone',color=orange,weight='bold')
    save(fig,'contours')
def meshplot():
    fig,axs=pair((7.3,2.95))
    for ax,lab,lim,title in zip(axs,['moc24','lam'],[(-1.9,2.4),(63.2,66.85)],['A   |   Euler grid near the throat','B   |   Laminar grid at the exit']):
        q=loadj('meshes')[lab]; nx,ny=q['nx'],q['ny']
        with grid_path(lab).open() as f:
            while not next(f).startswith('(10 (1 '):pass
            a=np.loadtxt(f,max_rows=(nx+1)*(ny+1)).reshape(nx+1,ny+1,2)/RT
        x,y=a[:,:,0],a[:,:,1]
        ax.grid(False);ax.plot(x,y,c=teal,lw=.35);ax.plot(x.T,y.T,c=teal,lw=.35)
        ax.plot(x[:,-1],y[:,-1],c=ink,lw=1.6)
        ax.set(xlim=lim,ylim=((-0.02,1.82) if lab=='moc24' else (6.4,7.34)),xlabel='x / r*',ylabel='r / r*',title=title)
    save(fig,'mesh')
if __name__=='__main__':geom();meshplot()
def st(lab):
    return np.genfromtxt(res/(lab+'_stations.csv'),delimiter=',',names=True)
def ex(lab):
    return np.genfromtxt(res/(lab+'_exit.csv'),delimiter=',',names=True)
def fieldfig():
    cm=LinearSegmentedColormap.from_list('noz',['#192842','#275785','#007775','#4cb299','#f6e492','#e98b47','#9b3532'])
    fig,axs=plt.subplots(2,1,figsize=(7.2,4.2),layout='constrained')
    for lab,ax in zip(['moc96','cone96'],axs):
        with np.load(res/(lab+'_mach.npz'),allow_pickle=False) as data:
            X=data['x']/RT;M=data['M']
        x,y=profile(lab[:-2])
        # Extend half cells for plotting only, with the nearest cell value.
        xs=np.r_[x[0],X.mean(axis=1),x[-1]]
        ys=np.interp(xs,x,y)
        xg,frac=np.meshgrid(xs,np.r_[0,(np.arange(96)+.5)/96,1],indexing='ij')
        mm=np.pad(M,1,mode='edge')
        ax.grid(False)
        p=ax.pcolormesh(xg,ys[:,None]*frac,mm,shading='gouraud',vmin=0,vmax=7,cmap=cm,rasterized=True)
        ax.contour(xg,ys[:,None]*frac,mm,levels=[1,2,3,4,5,6],colors='white',linewidths=.48)
        ax.plot(x,y,c=ink,lw=1.)
        ax.set(xlim=(x[0],x[-1]),ylim=(0,7.76),ylabel='r / r*',xlabel='x / r*',title=names[lab[:-2]]+'   |   Euler, fine grid')
    fig.colorbar(p,ax=axs,shrink=.86,label='Mach number',ticks=range(8))
    save(fig,'mach')
def compare():
    fig,axs=plt.subplots(3,2,figsize=(7.35,6.2),layout='constrained',sharex='col',sharey='row')
    for j,f in enumerate(['moc','cone']):
        a=st(f+'96')
        for i,(k,lbl) in enumerate(zip('MpT',['Mach number','p / p₀','T / T₀'])):
            ax=axs[i,j]
            ax.plot(a['x'],a['ref_'+k],c=ink,lw=1.1,ls='--',label='Quasi-1D',zorder=5)
            ax.plot(a['x'],a['area_'+k],c=colors[f],lw=2.2,label='Area mean')
            ax.plot(a['x'][::14],a['mass_'+k][::14],marker='o',ms=3.5,mfc='white',mec=colors[f],ls='',label='Mass mean')
            if not j:ax.set_ylabel(lbl)
            if i==0:ax.set_title(names[f]+'   |   Fine grid')
            if i==2:ax.set_xlabel('x / r*')
            if i==1:ax.set_yscale('log')
            ax.margins(x=.02)
    axs[0,0].legend(loc='lower right')
    save(fig,'theory')
    fig,axs=pair()
    for f in ['moc','cone']:
        d=ex(f+'96')
        for ax,k in zip(axs,['M','angle']):
            ax.plot(d['r'],d[k],c=colors[f],label=names[f])
    for ax,k,lbl in zip(axs,['M','angle'],['Exit Mach number','Flow angle (degrees)']):
        ax.set(xlabel='Fraction of exit radius',title=lbl,xlim=(0,1))
        ax.axvspan(.9,1,fc=grey,alpha=.09)
        ax.axhline(6 if k=='M' else 0,ls=':',c=ink,lw=.8)
    axs[1].legend(loc='upper left')
    save(fig,'exit')
    fig,(a,b)=pair((7.25,2.92))
    d=st('moc96');sh=loadj('design')['trials']['12']['shift']
    z=d['x'];i=z>=sh
    md=6-5*np.maximum(0,1-(z[i]-sh)/24)**2.35
    a.plot(z,d['axis_M'],c=teal,label='Fluent')
    a.plot(z[i],md,c=ink,ls='--',lw=1.1,label='MOC prescription')
    a.set(title='Axis Mach number',xlabel='x / r*');a.legend(loc='lower right')
    b.plot(z[i],d['axis_M'][i]-md,c=teal)
    b.set(title='Fluent minus design',xlabel='x / r*')
    b.axhline(0,c=ink,lw=.7,ls='--')
    save(fig,'axis')
def history(labs):
    fig,axs=pair((7.25,3.1))
    for ax,fam in zip(axs,['moc','cone']):
        for ny,c in zip([24,48,96],[grey,orange,teal]):
            key=fam+str(ny)
            d=np.loadtxt(res/(key+'_history.csv'),delimiter=',',skiprows=1)
            ax.semilogy(d[:,0],np.max(d[:,1:],axis=1),c=c,lw=1.15,label=str(ny)+' radial')
        ax.set(title=names[fam],xlabel='Iteration',ylim=(1e-15,10))
        ax.axhline(1e-5,c=ink,ls=':',lw=1.)
        ax.legend(fontsize=7.4)
    axs[0].set_ylabel('Largest scaled residual')
    save(fig,'residuals')
    fig,axs=plt.subplots(2,2,figsize=(7.2,4.75),layout='constrained')
    for ax,k,lbl in zip(axs.flat,['solver_M','cf','cd','core_span'],['Mass-weighted exit Mach','Vacuum thrust coefficient','Discharge coefficient','Core Mach range']):
        for fam in ['moc','cone']:
            ax.plot(range(3),[labs[fam+str(n)][k] for n in (24,48,96)],c=colors[fam],marker='o',ls='-' if fam=='moc' else '--',label=names[fam])
        ax.set(title=lbl,xticks=range(3),xticklabels=['Coarse','Medium','Fine'])
        ax.ticklabel_format(axis='y',useOffset=False)
        ax.margins(x=.1,y=.22)
    axs[0,0].legend(fontsize=7,ncol=2,loc='center')
    save(fig,'grid')
def visc():
    fig,axs=pair((7.25,3.1))
    for fam in ['moc48','lam']:
        d=ex(fam); c=teal if fam=='moc48' else colors['lam']
        for ax in axs:
            ax.plot(d['r'],d['M'],c=c,marker='o',ms=2.5,label='Euler' if fam=='moc48' else 'Laminar')
    axs[0].set(xlim=(0,1),title='Full exit plane')
    axs[1].set(xlim=(.95,1.001),title='Near-wall detail')
    axs[0].legend(loc='lower left')
    for ax in axs:ax.set(xlabel='Fraction of exit radius',ylabel='Mach number')
    save(fig,'viscous')
