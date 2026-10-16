import os,json
from pathlib import Path
E=Path(__file__).resolve().parents[1];os.environ['MPLCONFIGDIR']=str(E/'control/mpl');os.environ['MPLBACKEND']='Agg'
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(E/'fonts/wqy/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'));plt.rcParams.update({'font.family':'WenQuanYi Zen Hei','font.size':17,'axes.unicode_minus':False,'pdf.fonttype':42})
with np.load(E/'paper-source-data/edfig1d.npz') as z:
 fig,axs=plt.subplots(2,2,figsize=(13,8.2),sharex=True,gridspec_kw={'hspace':.09,'wspace':.18})
 for col,mag in enumerate(['radial','fm']):
  for method,color in [('DFT','black'),('xDeepH','#cf343c')]:
   a=z[mag+'-'+method];occ=2240;mid=(a[occ-1].max()+a[occ].min())/2;a=a-mid
   for row,(lo,hi) in enumerate([(.35,.85),(-.9,-.35)]):
    ax=axs[row,col];selected=np.where(np.any((a>=lo)&(a<=hi),axis=1))[0]
    for j,band in enumerate(selected):
     label=('论文 DFT' if method=='DFT' else '论文 xDeepH') if j==0 else None
     ax.plot(np.linspace(0,1,60),a[band],'.' if method=='DFT' else '-',color=color,ms=1.8,lw=.65,label=label,rasterized=method=='DFT')
    ax.set_ylim(lo,hi);ax.set_xlim(0,1);ax.spines['bottom' if row==0 else 'top'].set_visible(False)
  axs[0,col].set_title('磁矩沿径向' if mag=='radial' else '铁磁：磁矩沿 x 方向',pad=15)
  axs[0,col].tick_params(bottom=False,labelbottom=False);axs[1,col].set_xticks([0,1],['Γ','Z']);axs[1,col].set_xlabel('沿管轴的波矢路径')
  for ax in axs[:,col]:
   d=.012;kw=dict(transform=ax.transAxes,color='k',clip_on=False,lw=1.1);y=0 if ax is axs[0,col] else 1
   ax.plot((-d,d),(y-d,y+d),**kw);ax.plot((1-d,1+d),(y-d,y+d),**kw)
 axs[0,0].legend(frameon=False,fontsize=14,loc='upper right');fig.supylabel('能量相对各自带隙中点（eV）',x=.025);fig.suptitle('论文 Extended Data Fig. 1d 源数据',y=.99,fontsize=20);fig.subplots_adjust(left=.105,right=.98,top=.89,bottom=.12)
 fig.savefig(E/'paper-source-data/source-figure-1d.png',dpi=220);fig.savefig(E/'paper-source-data/source-figure-1d.pdf');plt.close(fig)
g=json.loads((E/'structure.json').read_text());pos=np.array(g['tube_pos_A']);x=np.array(g['tube_elements']);theta=np.array(g['tube_angles_rad']);pos[:,:2]-=np.array(g['tube_lattice_A']).diagonal()[:2]/2
fig,axs=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'wspace':.25})
for ax,view in zip(axs,['end','side']):
 xy=pos[:,[0,1]] if view=='end' else pos[:,[2,0]]
 for el,color,size,label in [(53,'#9671bc',16,'I'),(24,'#178965',28,'Cr')]:
  take=x==el;ax.scatter(*xy[take].T,s=size,c=color,label=label,zorder=3)
 chosen=np.where(x==24)[0][::4]
 if view=='end':
  radial=np.c_[np.cos(theta[chosen]),np.sin(theta[chosen])];ferro=np.tile([1.,0],(len(chosen),1));anchor=xy[chosen]
 else:
  radial=np.c_[np.zeros(len(chosen)),np.cos(theta[chosen])];ferro=np.tile([0.,1.],(len(chosen),1));anchor=xy[chosen]
 ax.quiver(*anchor.T,*radial.T,color='#2374bd',angles='xy',scale_units='xy',scale=.28,width=.007,label='径向磁矩',zorder=5);ax.quiver(*anchor.T,*ferro.T,color='#d84c38',angles='xy',scale_units='xy',scale=.28,width=.004,label='铁磁磁矩',zorder=6)
 ax.set_aspect('equal');ax.set_title('端视：管轴垂直纸面' if view=='end' else '侧视：管轴沿 z');ax.set_xlabel('x（Å）' if view=='end' else 'z（Å）');ax.set_ylabel('y（Å）' if view=='end' else 'x（Å）');ax.margins(.15)
axs[0].legend(fontsize=12,loc='upper left');fig.suptitle('(16,16) CrI₃ 理想纳米管：256 原子，未经弛豫',fontsize=20);fig.subplots_adjust(left=.06,right=.97,bottom=.14,top=.86);fig.savefig(E/'nanotube-structure.png',dpi=220);fig.savefig(E/'nanotube-structure.pdf');plt.close(fig)
