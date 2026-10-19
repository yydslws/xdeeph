from common import *
import numpy as np,zipfile,xml.etree.ElementTree as ET,io,itertools,tomllib
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
bidx=np.arange(2230,2250)
def metrics(y,x):
 d=y-x;shift=float(np.median(d));s,c=np.linalg.lstsq(np.c_[x.ravel(),np.ones(x.size)],y.ravel(),rcond=None)[0];r=y-s*x-c
 return dict(raw_MAE_meV=float(np.mean(abs(d))*1000),shift_eV=shift,shift_MAE_meV=float(np.mean(abs(d-shift))*1000),s=float(s),c_eV=float(c),affine_MAE_meV=float(np.mean(abs(r))*1000)),(d,d-shift,r)
def paper():
 out={}
 with zipfile.ZipFile(O/'paper-source-data/43588_2023_424_MOESM3_ESM.xlsx') as z:
  for sh in json.loads((O/'paper-source-data/inventory.json').read_text()):
   if '1d' not in sh['name']:continue
   rows=ET.fromstring(z.read(sh['target'])).findall('.//m:sheetData/m:row',NS)[1:];a=np.empty((9088,60))
   for i,row in enumerate(rows):
    for cell in row:
     if cell.attrib.get('t') in ['s','str','inlineStr']:continue
     val=cell.find('m:v',NS)
     if val is None:continue
     col=''.join(c for c in cell.attrib['r'] if c.isalpha());j=0
     for c in col:j=j*26+ord(c)-64
     if 2<=j<=61:a[i,j-2]=float(val.text)
   assert np.isfinite(a).all();a=a.T;assert (np.sum(a<0,axis=1)==2240).all();mid=(a[:,2239].max()+a[:,2240].min())/2
   name=('radial' if 'left;' in sh['name'] else 'fm')+('-DFT' if '; DFT)' in sh['name'] else '-xDeepH');out[name]=a-mid
 return out

def A():
 p=paper();our={}
 for m in models:
  for mag in ['radial','fm']:our[m['id'],mag]=np.full((60,9088),np.nan)
 with (O/'bands.csv').open() as f:
  for r in csv.DictReader(f):our[r['model'],r['magnetic_structure']][int(r['k_index']),int(r['band_index'])-1]=float(r['energy_eV'])
 summary=[];byband=[];byk=[]
 for mag in ['radial','fm']:
  pairs=[('paper-xDeepH','DFT',p[mag+'-xDeepH'],p[mag+'-DFT'])]
  for m in models:
   for ref in ['DFT','xDeepH']:pairs.append((m['id'],ref,our[m['id'],mag],p[mag+'-'+ref]))
  for model,ref,y,x in pairs:
   for domain in ['edge20','original_DFT_window']:
    mask=(((p[mag+'-DFT']>=.35)&(p[mag+'-DFT']<=.85))|((p[mag+'-DFT']>=-.9)&(p[mag+'-DFT']<=-.35))) if domain!='edge20' else np.isin(np.arange(9088),bidx)[None,:]*np.ones((60,1),bool)
    assert np.isfinite(y[mask]).all();met,res=metrics(y[mask],x[mask]);summary.append(dict(model=model,mag=mag,reference=ref,domain=domain,n=int(mask.sum()),**met))
    if domain!='edge20':continue
    yy=y[:,bidx];xx=x[:,bidx];met,res=metrics(yy,xx)
    for axis,container in [(0,byband),(1,byk)]:
     for j in range(20 if axis==0 else 60):
      v=[r[:,j] if axis==0 else r[j] for r in res];container.append(dict(model=model,mag=mag,reference=ref,index=int(bidx[j]+1 if axis==0 else j),raw_MAE_meV=float(abs(v[0]).mean()*1000),shift_MAE_meV=float(abs(v[1]).mean()*1000),affine_MAE_meV=float(abs(v[2]).mean()*1000),shift_mean_signed_meV=float(v[1].mean()*1000)))
    summary[-2 if False else -1]['affine_adjacent_k_abs_change_meV']=float(np.mean(abs(np.diff(res[2],axis=0)))*1000) if summary[-1]['domain']=='edge20' else None
 csvout(E/'A-summary.csv',summary);csvout(E/'A-by-band.csv',byband);csvout(E/'A-by-k.csv',byk)
 save(C/'A-status.json',dict(complete=True,primary='edge20',supplement='original DFT window; same window as old report',alignment='each dataset global midgap, then optimal L1/OLS',xlsx_reparsed=True))
 print('A done',flush=True)

def edgekeys(x,pos,lat):
 shifts=np.array(list(itertools.product([-1,0,1],repeat=3)),int);rad=np.where(x==24,6.,7.)*.529177210903;keys=[];vec=[]
 for sh in shifts:
  delta=pos[None,:,:]-pos[:,None,:]+sh@lat;dist=np.linalg.norm(delta,axis=2);ii,jj=np.where((dist>1e-7)&(dist<=rad[:,None]+rad[None,:]+1e-8));keys.extend(np.c_[np.tile(sh,(len(ii),1)),ii,jj]);vec.extend(delta[ii,jj])
 return np.array(keys),np.array(vec)
def distributions(x,pos,keys,vec,layer,anglecut):
 i,j=keys[:,3],keys[:,4];ds=np.linalg.norm(vec,axis=1);d={}
 for a,b,name in [(24,53,'Cr-I'),(24,24,'Cr-Cr'),(53,53,'I-I')]:
  mask=(x[i]==a)&(x[j]==b)&(ds>1e-7)
  if name=='Cr-Cr':d[name+'/all']=ds[mask];continue
  for side in ['inner','outer','cross']:
   select=layer[j]==(-1 if side=='inner' else 1) if name=='Cr-I' else ((layer[i]==layer[j])&(layer[i]==(-1 if side=='inner' else 1)))
   if side=='cross':select=(layer[i]!=layer[j]) if name=='I-I' else np.zeros(len(keys),bool)
   if np.any(mask&select):d[name+'/'+side]=ds[mask&select]
 for side,sgn in [('inner',-1),('outer',1)]:
  angles=[]
  for center in np.flatnonzero((x==53)&(layer==sgn)):
   vv=vec[(i==center)&(x[j]==24)&(ds<anglecut)]
   for u,v in itertools.combinations(vv,2):angles.append(np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1))))
  d['Cr-I-Cr/'+side]=np.array(angles)
 return d

def B():
 graph=Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz');g=json.loads((O/'structure.json').read_text());x=np.array(g['tube_elements']);pos=np.array(g['tube_pos_A']);lat=np.array(g['tube_lattice_A']);center=np.diag(lat)[:2]/2;rr=np.linalg.norm(pos[:,:2]-center,axis=1);layer=np.sign(rr-g['tube_radius_A']).astype(int);layer[x==24]=0
 # first/second Cr-I shell gap in the planar primitive geometry
 xp=np.array(g['primitive_elements']);pp=np.array(g['primitive_pos_A']);ll=np.array(g['primitive_lattice_A']);kk,vv=edgekeys(xp,pp,ll);dd=np.linalg.norm(vv[(xp[kk[:,3]]==24)&(xp[kk[:,4]]==53)],axis=1);unique=np.unique(np.round(dd,3));gap=np.where(np.diff(unique)>.3)[0][0];anglecut=float((unique[gap]+unique[gap+1])/2)
 keys,vec=edgekeys(x,pos,lat);tube=distributions(x,pos,keys,vec,layer,anglecut);rows=[];detail=[];cache={}
 with zipfile.ZipFile(graph) as z:
  def rd(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
  ids=list(map(str,rd('__info__:all_structure_id')))
  for m in models:
   split=Path(m['source']).parent/'dataset_split.json';ss=sha(split)
   if ss not in cache:
    train=json.loads(split.read_text())['train'];ranges={};seen=set()
    for sid in train:
     ix=ids.index(str(sid));tx=rd(f'{ix}:x');tp=rd(f'{ix}:pos');tk=rd(f'{ix}:edge_key');tv=rd(f'{ix}:edge_attr')[:,1:];tl=np.sign(tp[:,2]-tp[tx==24,2].mean()).astype(int);tl[tx==24]=0
     dist=distributions(tx,tp,tk,tv,tl,anglecut);seen.add(hashlib.sha256(tp.tobytes()).hexdigest())
     for name,values in dist.items():
      if not len(values):continue
      r=ranges.setdefault(name,dict(min=float('inf'),max=-float('inf'),n=0));r['min']=min(r['min'],float(values.min()));r['max']=max(r['max'],float(values.max()));r['n']+=len(values)
    cache[ss]=(ranges,len(train),len(seen))
   ranges,nt,ng=cache[ss]
   for name,v in tube.items():
    r=ranges[name];outside=np.maximum(np.maximum(r['min']-v,v-r['max']),0);mask=outside>1e-8
    rows.append(dict(model=m['id'],quantity=name,training_structures=nt,training_unique_geometries=ng,training_count=r['n'],training_min=r['min'],training_max=r['max'],tube_count=len(v),tube_min=float(v.min()),tube_max=float(v.max()),outside_count=int(mask.sum()),outside_fraction=float(mask.mean()),maximum_excess=float(outside.max()),unit='degree' if 'Cr-I-Cr' in name else 'Angstrom'))
    detail.extend(dict(model=m['id'],quantity=name,index=j,value=float(val),excess=float(ex)) for j,(val,ex) in enumerate(zip(v,outside)))
 csvout(E/'B-coverage.csv',rows);csvout(E/'B-tube-values.csv',detail);save(C/'B-status.json',dict(complete=True,edge_convention='OpenMX pair support: sum of Cr6/I7 orbital radii in bohr; exact training stored edges',tube_directed_edges=len(keys),angle_cutoff_A=anglecut,planar_CrI_shell_distances_A=unique.tolist(),layer_mapping='tube inner/outer compared to planar lower/upper I; also symmetric structure',split_hashes=list(cache)))
 print('B done',flush=True)
if __name__=='__main__':A();B()
