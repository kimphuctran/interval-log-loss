"""Generate the optional two-panel diagnostic from thermal/audit.py summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams.update({'font.family':'serif','axes.spines.right':False,
                     'axes.spines.top':False, 'font.size':9, 'pdf.fonttype':42,
                     'axes.linewidth':.65, 'axes.titlesize':10,
                     'xtick.labelsize':8,'ytick.labelsize':8})
src=Path('thermal')
tab=pd.read_csv(src/'summary.csv')
fig,(left,right)=plt.subplots(1,2,figsize=(6.55,2.62))
fig.subplots_adjust(left=.085,right=.983,top=.89,bottom=.19,wspace=.31)
for ax in (left,right):
    ax.grid(axis='y',color='#d8dfe0',lw=.55)
    ax.set_axisbelow(True)
right.axhline(0,color='#43484a',lw=.8)
for split,name,c,ls,marker in [('valid','Train (48)','#235275','-','o'),('test','Test (120)','#a8441f','--','s')]:
    a=pd.read_csv(src/(split+'_by_id.csv'))
    x=np.sort(a.base.values)
    left.step(np.r_[.011,x,6.],np.r_[0,np.arange(1,len(x)+1)/len(x),1],
              where='post',color=c,label=name,lw=1.6,ls=ls)
    rows=tab[(tab.split==split)&tab.metric.str.startswith('T')]
    rows=rows.assign(Tval=rows.metric.str[1:].astype(float)).query('.85<=Tval<=1.40')
    right.plot(rows.Tval,1000*rows['mean'],color=c,label=name,lw=1.3,ls=ls,marker=marker,ms=3.1)
    right.fill_between(rows.Tval,1000*rows.lo,1000*rows.hi,color=c,lw=0,alpha=.17)
left.set_xscale('log')
left.set(xlim=(.011,6),ylim=(-.02,1.02),xlabel='Reference NLL (nats per token)',ylabel='Cumulative fraction')
left.set_xticks([.02,.05,.1,.2,.5,1,2,5],labels=['.02','.05','.1','.2','.5','1','2','5'])
left.xaxis.set_minor_locator(ticker.NullLocator())
left.set_title('(a) Mean loss per question',loc='left')
left.legend(loc='lower center',bbox_to_anchor=(.50,.01),fontsize=8,frameon=False,handlelength=1.7)
right.set(xlim=(.83,1.42),xlabel='Temperature',ylabel='NLL change (mnats per token)')
right.set_title('(b) Unfiltered temperature scaling',loc='left')
right.legend(loc='upper right',fontsize=8,frameon=False,handlelength=1.7)
fig.savefig(src/'temperature.pdf',metadata={'CreationDate':None,'ModDate':None})
