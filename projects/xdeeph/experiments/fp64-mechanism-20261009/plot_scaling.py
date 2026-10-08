from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
OUT=Path(__file__).parent
r=rows(OUT/'scaling-models.csv');fits=rows(OUT/'scaling-slopes.csv');fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for row in fits:
 a=[v for v in r if v['material']==row['material'] and v['run_id']==row['run_id']];x=np.array([float(v['lambda'])for v in a]);label=row['material']+' '+('G160' if row['material']=='CrI3' else 'G96')+' '+('long' if row['run_id'].endswith('-long') else 'short')
 for ax,key in zip(axes,('DTR','R')):
  y=np.array([float(v[key])for v in a]);p=np.polyfit(np.log(x),np.log(y),1);line=ax.loglog(x,y,'o-',label=label+f' (p={p[0]:.3f})')[0];ax.loglog(x,np.exp(np.polyval(p,np.log(x))),'--',color=line.get_color(),alpha=.5,lw=1)
for ax,key in zip(axes,('DTR','R')):
 ax.set(xlabel=r'$\lambda$',ylabel=key);ax.xaxis.set_major_locator(FixedLocator([.25,.5,1,2,4]));ax.xaxis.set_major_formatter(FixedFormatter(['0.25','0.5','1','2','4']));ax.xaxis.set_minor_locator(NullLocator());ax.grid(which='both',alpha=.25);ax.legend(fontsize=8)
fig.text(.5,.01,'Dashed lines: least-squares fits over all five scales',ha='center',fontsize=9);fig.tight_layout(rect=[0,.03,1,1]);fig.savefig(OUT/'scaling-loglog.png',dpi=180);fig.savefig(OUT/'scaling-loglog.pdf');plt.close(fig)
