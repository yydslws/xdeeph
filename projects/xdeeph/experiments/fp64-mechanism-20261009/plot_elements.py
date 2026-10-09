from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
OUT=Path(__file__).parent/'crossing'
a=rows(OUT/'matrix-elements.csv');m=read(OUT/'manifest.json')
for info in m['edges']:
 edge=info['edge']
 for root in (0,1):
  selected=[r for r in a if int(r['edge'])==edge and int(r['root_index'])==root]
  elements=list(dict.fromkeys((int(r['matrix_row']),int(r['matrix_col']))for r in selected))
  fig,axes=plt.subplots(len(elements),4,figsize=(16,2.6*len(elements)),squeeze=False)
  for n,(i,j)in enumerate(elements):
   for col,(scale,comp)in enumerate([('coarse','real'),('coarse','imag'),('fine','real'),('fine','imag')]):
    rs=[r for r in selected if r['scale']==scale and int(r['matrix_row'])==i and int(r['matrix_col'])==j]
    x=np.array([float(r['serialized_delta_deg'])for r in rs]);y=np.array([float(r[comp])for r in rs]);ax=axes[n,col];ax.plot(x,y,'-',lw=1);ax.axvline(0,color='black',ls=':',lw=.7);ax.set_title(f'H[{i},{j}] {comp} / {scale}',fontsize=9);ax.grid(alpha=.2);ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useOffset=True)
    if n==len(elements)-1:ax.set_xlabel('serialized angle - theta* (deg)')
  fig.suptitle(f'Edge {edge}: {info["kind"]}, theta*={info["theta_stars_deg"][root]:.12f} deg',fontsize=12);fig.tight_layout(rect=[0,0,1,.975]);fig.savefig(OUT/f'edge-{edge}-root-{root}-elements.png',dpi=150);fig.savefig(OUT/f'edge-{edge}-root-{root}-elements.pdf');plt.close(fig)
