"""Generate long-horizon vector graphic from recorded binned means."""
from pathlib import Path
import sys
import os
for name in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS'.split():
    os.environ[name]='1'
sys.path.insert(0,str(Path('src').resolve()))
from analysis_tables import plt,style,COLORS,np,pd

def plot(folder=Path('longrun')):
    style()
    z=pd.read_csv(folder/'bins.csv')
    z=z[z.K==16]
    assert len(z)==16
    fig,ax=plt.subplots(1,2,figsize=(7.60,2.7))
    fixed=z[z.rho==0]
    x=128*(1+fixed.bin.values)
    ax[0].plot(x,fixed.raw_tv,lw=1.6,marker='^',ms=4,color=COLORS[0],label='Proposal')
    for rho,colour,marker,name in [(0,COLORS[1],'o','Fixed budget'),(.001,COLORS[2],'s','Replenishment')]:
        u=z[z.rho==rho]
        ax[0].plot(x,u.tv,lw=1.75,marker=marker,ms=4,color=colour,label=name)
        ax[1].plot(np.r_[0,x],np.r_[0,u.cum_kl],lw=1.75,marker=marker,ms=4,color=colour,label=name)
    ax[0].set_ylabel('Mean total variation')
    ax[1].set_ylabel('Cumulative conditional KL (nats)')
    ax[0].set_title('Departure from the reference',loc='left',size=10.4)
    ax[1].set_title('Divergence on observed histories',loc='left',size=10.4)
    for i,a in enumerate(ax):
        a.set_xticks(np.arange(0,1025,256))
        a.set_xlim(0,1050)
        a.set_ylim(bottom=-.002 if i==0 else -.04)
        a.set_xlabel('End of 128-position bin')
        a.grid(axis='y',color='#DDE4E7',lw=.65)
        a.legend(loc='center right' if i==0 else 'upper left',fontsize=8,ncol=1)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(folder/'trajectory.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    plt.close(fig)
if __name__=='__main__':plot()
