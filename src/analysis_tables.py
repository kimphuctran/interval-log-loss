"""Rebuild summary tables, cluster bootstrap and figures from token ledgers."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

NAMES={'pythia':'Pythia','smol':'SmolLM2','qwen':'Qwen2.5'}
DOM={'wiki':'WikiText','gsm8k':'GSM8K','lambada':'LAMBADA'}
METHODS=['temp','fixed','volume','bayes','ray','fixedguard','joint']
COLORS=['#9B4438','#264968','#07816F','#A96F0B']
def worst(x):
    a=x.cumsum(1)
    a=np.column_stack([np.zeros(len(x)),a])
    return np.max(a-np.minimum.accumulate(a,axis=1),axis=1)
def exact(x):
    n=x.shape[1];t=np.column_stack([np.zeros(len(x)),x.cumsum(1)])
    i,j=np.triu_indices(n+1,1)
    return np.maximum(0,(t[:,j]-t[:,i]).max(1))
def metrics(df,k):
    a=df[k].to_numpy().reshape(-1,32);g=df.digit.to_numpy().reshape(-1,32)
    w=worst(a);d=worst(a*g)
    assert np.allclose(w,exact(a)) and np.allclose(d,exact(a*g))
    ntok=(g.sum(1)>0).sum()
    return dict(n=len(a),delta=a.mean(),ppl=np.exp(df.base.mean()+a.mean()),ppl_pct=100*np.expm1(a.mean()),
          digittokens=g.sum(),digitpassages=ntok,digitdelta=(a*g).sum()/max(1,g.sum()),
          mx=w.max(),p95=np.quantile(w,.95),bad=int((w>.5+1e-9).sum()),
          dmx=d.max(),dbad=int((d>.1+1e-9).sum()),prefix=a.cumsum(1).max(),
          baseppl=np.exp(df.base.mean()),baseacc=df.base_acc.mean(),
          acc=df[k+'_acc'].mean() if k+'_acc' in df else np.nan,
          share=df[k+'_share'].mean() if k+'_share' in df else np.nan,
          gain=df.gain.mean(),veto=(df.gain==0).mean(),mean_dH=df.dH.mean())
def paired(df,R=20000):
    # Reuse the same resampled clusters for every comparison within a cell.
    id1=df.id.str.split(':').str[0]
    v=df.groupby(id1,sort=True)[['joint','volume','ray']].sum().values
    counts=df.groupby(id1,sort=True).size().values
    rng=np.random.default_rng(17981);g=len(counts)
    weights=rng.multinomial(g,np.ones(g)/g,size=R)
    estimates=weights@v/(weights@counts)[:,None]
    t=v.sum(0)/counts.sum()
    result={'clusters':g}
    for name,i in [('base',None),('volume',1),('ray',2)]:
        diff=estimates[:,0]-(0 if i is None else estimates[:,i])
        result[name+'_mean']=t[0]-(0 if i is None else t[i])
        result[name+'_lo'],result[name+'_hi']=np.quantile(diff,[.025,.975])
        result[name+'_low9'],result[name+'_high9']=np.quantile(diff,[.025/9,1-.025/9])
    return result

def analyze(dest='out',keys=tuple(NAMES),corpora=tuple(DOM),n=120):
    dest=Path(dest);stats=[];ci=[];stress=[];layers=[]
    for key in keys:
        v=pd.read_csv(dest/(key+'_valid.csv'))
        v=v[v.setting.str.startswith('fixed')].groupby('setting').delta.mean()
        for setting,y in v.items():layers.append(dict(model=key,setting=setting,delta=y))
        nominal=float(v.idxmin().split('_')[-1])
        for corpus in corpora:
            path=dest/f'{key}_{corpus}.csv'
            if not path.exists(): continue
            df=pd.read_csv(path)
            if len(df)!=n*32: continue
            assert np.array_equal(df.pos,np.tile(np.arange(17,49),n))
            assert df.id.nunique()==n and df.groupby('id').size().eq(32).all()
            assert np.isfinite(df.select_dtypes('number')).all().all()
            assert df.dH.min()>=-1e-10
            for k in METHODS:
                row=metrics(df,k)
                if k in ['joint','ray','fixedguard']: assert row['bad']==row['dbad']==0
                if k=='bayes': assert row['prefix']<=.5+1e-9
                stats.append(dict(model=key,data=corpus,method=k,reduced=int((df.gain<nominal-1e-6).sum()/16),**row))
            ci.append(dict(model=key,data=corpus,**paired(df)))
        sp=dest/f'{key}_wiki_stress.csv'
        if sp.exists() and len(pd.read_csv(sp))==48*32:
            df=pd.read_csv(sp)
            for k in METHODS[1:]:
                stress.append(dict(model=key,method=k,**metrics(df,k)))
    path=dest/'summary';path.mkdir(exist_ok=True)
    for name,rows in [('metrics',stats),('bootstrap',ci),('stress',stress),('sweep',layers)]:
        if rows:pd.DataFrame(rows).to_csv(path/(name+'.csv'),index=False)
    if (dest/'sensitivity.csv').exists():
        s=pd.read_csv(dest/'sensitivity.csv')
        s['digloss']=s.x*s.digit
        a=s.groupby(['B','C','eta']).agg(delta=('x','mean'),retention=('share','mean'),
            globalmax=('D','max'),digitmax=('D_digit','max'),digitcount=('digit','sum'),digitloss=('digloss','sum'))
        a['digitdelta']=a.digitloss/a.digitcount
        a.to_csv(path/'sensitivity_summary.csv')
    return pd.DataFrame(stats),pd.DataFrame(ci)

def style():
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,
            'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
            'axes.edgecolor':'#A3AFB8','axes.labelcolor':'#25394B','text.color':'#122D41',
            'xtick.color':'#344D60','ytick.color':'#344D60','ytick.major.size':0,
            'axes.axisbelow':True,'legend.frameon':False})
def theory_figure(folder):
    style()
    fig,ax=plt.subplots(1,2,figsize=(7.55,2.95))
    n=np.arange(1,33)
    for i,B in enumerate([.5,1.,2.,3.]):
        c=np.exp(-B)
        a=B*(1-(1-c)**n)/c
        ax[0].plot(n,a,color=COLORS[i],lw=1.85,label=f'B = {B:g}')
    ax[0].set(xlabel='Horizon (tokens)',ylabel='Sharp cumulative KL bound (nats)',xlim=(1,32),yscale='log',xticks=[1,8,16,24,32])
    ax[0].set_yticks([.5,1,2,5,10,20,50],labels=['0.5','1','2','5','10','20','50'])
    ax[0].grid(axis='y',alpha=.3)
    ax[0].set_title('a   Effect of the allowance',loc='left',fontweight='bold',fontsize=10)
    ax[0].legend(ncol=2,loc='lower right',bbox_to_anchor=(1,.365),fontsize=8,columnspacing=.8,handlelength=1.3)
    B=2;c=np.exp(-B)
    for i,e in enumerate([.2,.05,.005,1.e-6]):
        u=1-c*(1-e)
        k=(1-e)*B+e*np.log(e/u)
        a=k*(1-u**n)/(1-u)
        ax[1].plot(n,a,color=COLORS[i],lw=1.9,label=rf'$\epsilon$ = {e:g}')
    ax[1].plot(n,B*(1-(1-c)**n)/c,lw=1.2,color='black',ls='--',label='Supremum')
    ax[1].set(xlabel='Horizon (tokens)',ylabel='Expected cumulative KL (nats)',xlim=(1,32),ylim=(0,16),xticks=[1,8,16,24,32])
    ax[1].grid(axis='y',alpha=.3)
    ax[1].set_title('b   Binary construction at B = 2',loc='left',fontweight='bold',fontsize=10)
    ax[1].legend(fontsize=7.8,ncol=2,loc='lower right',columnspacing=.7,handlelength=1.4)
    fig.tight_layout(w_pad=2.2);fig.savefig(folder/'limit.pdf',bbox_inches='tight');plt.close(fig)

def empirical_figure(stats,ci,folder):
    style()
    n=len(ci); y=np.arange(n)[::-1]
    fig,ax=plt.subplots(1,2,figsize=(7.65,4.0),gridspec_kw={'width_ratios':[1.08,1]})
    for a in ax:
        a.set_ylim(-.7,n-.3);a.grid(axis='x',alpha=.32)
        for i in range(3,n,3): a.axhline(n-i-.5,color='#CBD4D9',lw=.8)
    ax[0].axvline(0,color='#899AA6',lw=.9)
    for i,row in ci.iterrows():
        a,b,v=[row['base_'+s]*1000 for s in ('lo','hi','mean')]
        ax[0].plot([a,b],[y[i]]*2,lw=1.65,color=COLORS[1])
        ax[0].plot(v,y[i],'o',color=COLORS[1],ms=4.8)
    ax[0].set_yticks(y,[f'{NAMES[row.model]}   {DOM[row.data]}' for _,row in ci.iterrows()],fontsize=8.6)
    if ci.base_lo.min() < -.025:
        ax[0].set_xscale('asinh',linear_width=4)
        ticks=[-125,-50,-20,-8,-3,0,3]
        ax[0].set_xticks(ticks,labels=[str(t) for t in ticks],fontsize=8)
        ax[0].minorticks_off()
    ax[0].set_xlabel('Change in loss (millinats / token)')
    ax[0].set_title('a   Filtered vs. reference',fontsize=10,fontweight='bold',loc='left')
    for i,(k,name,col,marker) in enumerate([('volume','Proposal',COLORS[0],'o'),('bayes','Mixture',COLORS[3],'^'),('joint','Filtered',COLORS[2],'s')]):
        v=stats[stats.method==k]
        ax[1].scatter(v.mx,y+(1-i)*.205,marker=marker,color=col,s=20,label=name,zorder=3)
    ax[1].axvline(.5,ls='--',color='#43586A',lw=1.2)
    ax[1].set_yticks([]);ax[1].set_xscale('log')
    ticks=[.1,.2,.5,1,2,5,10,20];minv,maxv=ax[1].get_xlim()
    ticks=[x for x in ticks if minv*.85<x<maxv*1.1]
    ax[1].minorticks_off();ax[1].set_xticks(ticks,labels=[f'{x:g}' for x in ticks])
    ax[1].set_xlabel('Worst interval excess (nats, log scale)')
    ax[1].set_title('b   Maximum across passages',fontsize=10,fontweight='bold',loc='left')
    ax[1].legend(loc='upper center',bbox_to_anchor=(.50,-.13),ncol=3,fontsize=8,columnspacing=.8,handletextpad=.1,handlelength=1.2)
    fig.tight_layout(w_pad=1.4);fig.savefig(folder/'tradeoff.pdf',bbox_inches='tight');plt.close(fig)

def route_figure(dest,folder):
    style()
    v=pd.read_csv(Path(dest)/'summary'/'sweep.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.55,2.55))
    from matplotlib.colors import TwoSlopeNorm
    for ax,k in zip(axes,NAMES):
        m=v[v.model==k].copy()
        if m.empty:continue
        labels=[tuple(row.split('_')[1:3]) for row in m.setting.iloc[::2]]
        values=m.delta.values.reshape(4,2)*1000
        norm=TwoSlopeNorm(vmin=-8,vcenter=0,vmax=45)
        ax.imshow(values,cmap='RdBu_r',norm=norm,aspect='auto')
        ax.set_yticks(range(4),[f'{s} → {d}' for d,s in labels])
        ax.set_xticks([0,1],['0.05','0.15']);ax.set_xlabel('Nominal gain')
        ax.set_title(NAMES[k],fontweight='bold',fontsize=10)
        for (i,j),val in np.ndenumerate(values):
            ax.text(j,i,f'{val:+.1f}',va='center',ha='center',fontsize=9,
                    color='white' if val>26 or val<-4.5 else '#152733')
    fig.tight_layout(w_pad=1.5);fig.savefig(folder/'routes.pdf',bbox_inches='tight');plt.close(fig)

def path_figure(dest,folder):
    style()
    g=pd.read_csv(Path(dest)/'generation.csv')
    fig,ax=plt.subplots(1,2,figsize=(7.65,3.15))
    g['block']=(g.step-1)//16+1
    vals=g.groupby(['id','block'])[['rawtv','tv','share']].mean()
    mean=vals.groupby('block').mean()
    for col,name,color in [('rawtv','Proposal',COLORS[0]),('tv','Filtered',COLORS[2])]:
        a=vals[col].unstack().to_numpy()
        weights=np.random.default_rng(42).multinomial(len(a),np.ones(len(a))/len(a),size=20000)/len(a)
        lo,hi=np.quantile(weights@a,[.025,.975],axis=0)
        ax[0].fill_between(mean.index,lo,hi,color=color,alpha=.16,lw=0)
        ax[0].plot(mean.index,mean[col],color=color,lw=2,marker='o',ms=4,label=name)
    ax[0].set(xticks=range(1,7),xlabel='Generated block (16 tokens)',ylabel='Mean total variation',ylim=(0,.053))
    ax[0].legend(loc='lower left',fontsize=8,ncol=1)
    ax[0].set_title('a   Distance from the reference',loc='left',fontweight='bold',fontsize=10)
    path=g.pivot(index='step',columns='id',values='conditional_kl').cumsum()
    ax[1].plot(path.index,path.to_numpy(),lw=.75,alpha=.24,color=COLORS[1])
    ax[1].plot(path.index,path.mean(1),lw=2,color=COLORS[1],label='Sample mean')
    ax[1].axhline(.5*np.exp(.5),lw=1,ls='--',color=COLORS[0],label='Uniform expectation bound')
    ax[1].set(xlabel='Generated tokens',ylabel='Cumulative KL (nats)',xlim=(1,96),xticks=[1,16,32,48,64,80,96],ylim=(0,max(.97,path.max().max()*1.08)))
    ax[1].set_title('b   Conditional KL on sampled histories',loc='left',fontweight='bold',fontsize=10)
    ax[1].legend(fontsize=7.6,loc='upper left',bbox_to_anchor=(0,0.82))
    for a in ax:a.grid(axis='y',alpha=.3)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(Path(folder)/'paths.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    dest=Path('out');folder=Path('figures');folder.mkdir(parents=True,exist_ok=True)
    stats,ci=analyze(dest)
    theory_figure(folder);route_figure(dest,folder)
    if len(ci): empirical_figure(stats,ci,folder)
    print(ci.round(6).to_string(index=False))
    if len(stats):print(stats[stats.method.isin(['volume','joint','ray','bayes'])].round(5).to_string(index=False))

    if (dest/'generation.csv').exists(): path_figure(dest,folder)
