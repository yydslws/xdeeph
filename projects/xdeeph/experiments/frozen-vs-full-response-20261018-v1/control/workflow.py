from response_core import *
import itertools,traceback

def paths(rec,zero_only=False):
 u=unit(rec);atoms=np.flatnonzero(np.isin(rec['x'],[24,28]));i=int(atoms[0]);lat=rec['lattice'].reshape(3,3);candidates=[]
 for j in atoms:
  if j==i:continue
  for a,b in itertools.product(range(-2,3),repeat=2):
   rr=np.array([a,b,0]);dist=np.linalg.norm(rec['pos'][j]+rr@lat-rec['pos'][i]);candidates.append((float(dist),int(j),a,b))
 _,j,ra,rb=min(candidates);T={a:tangent(u[a]) for a in [i,j]};out=[dict(kind='original',v=u.copy()),dict(kind='zero',v=u.copy())]
 if zero_only:return out,dict(i=i,j=j,R=[ra,rb,0],M=(T[i].T@T[j]).tolist())
 for deg in [5,10,15,20]:
  th=np.deg2rad(deg)
  for site,axis,sgn in itertools.product([i,j],range(2),[-1,1]):
   v=u.copy();q=sgn*th;v[site]=u[site]*np.cos(q)+T[site][:,axis]*np.sin(q);out.append(dict(kind='single',site=site,axis=axis,angle=deg,sign=sgn,v=v))
  for a,b,si,sj in itertools.product(range(2),range(2),[-1,1],[-1,1]):
   v=u.copy()
   for site,axis,sgn in [(i,a,si),(j,b,sj)]:v[site]=u[site]*np.cos(th)+T[site][:,axis]*np.sin(sgn*th)
   out.append(dict(kind='pair',a=a,b=b,si=si,sj=sj,angle=deg,v=v))
  for sgn in [-1,1]:
   q=sgn*th;rot=np.array([[np.cos(q),0,np.sin(q)],[0,1,0],[-np.sin(q),0,np.cos(q)]]);out.append(dict(kind='global',angle=deg,sign=sgn,v=u@rot.T))
 return out,dict(i=i,j=j,R=[ra,rb,0],M=(T[i].T@T[j]).tolist(),periodic_collective_site=True)

def run(mi,si,phase):
 assert os.environ.get('SLURM_JOB_ID');m=MS[mi];mat=m['material'];sel=SEL[mat]['selected'][si];sid=sel['id'];root=E/phase/m['id']/sid;root.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(GRAPHS[mat]) as z:rec=p.record(z,sel['index'])
 states,meta=paths(rec,phase=='zero');records=[(sel['index'],sid+f'__r{k:03d}',None if k==0 else serialize(rec,s['v'])) for k,s in enumerate(states)];prot,t=setup_task(m,root,records);mon=p.Monitor(t.scratch);passed=False
 try:
  with t:
   predpaths=infer_task(t,m,records);counts,S=p.sb_for(rec,mat,prot);u=unit(rec);nelec=288 if mat=='NiBr2' else 280
   with p.h5py.File(predpaths[records[0][1]]) as hf:assert hf['entries'].dtype==np.complex128,('native output dtype',hf['entries'].dtype)
   H0=p.pc.read_hdf5_blocks(predpaths[records[0][1]],rec['edge_key'],counts);Hz=p.pc.read_hdf5_blocks(predpaths[records[1][1]],rec['edge_key'],counts);maxh=max(float(abs(a-b).max()) for a,b in zip(H0,Hz));assert all(h.dtype==np.complex128 for h in H0)
   with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):
    band=Bands(rec,counts,S,nelec,8);e0,g0,_=band.evaluate(H0);ez,gz,_=band.evaluate(Hz);zero=dict(passed=maxh<=1e-10 and abs(e0-ez)<=1e-10,max_H_difference_eV=maxh,energy_difference_eV=ez-e0,original_energy_eV=e0,gap_eV=g0)
    save(root/'zero-check.json',zero);assert zero['passed'],zero
    rows=[];checks=[]
    if phase!='zero':
     fine=Bands(rec,counts,S,nelec,12) if phase.startswith('pilot') else None
     for k,state in enumerate(states[2:],2):
      H=p.pc.read_hdf5_blocks(predpaths[records[k][1]],rec['edge_key'],counts);F=freeze(H0,rec['edge_key'],counts,u,state['v']);ef,gf,W=band.evaluate(F,True);eh,gh,_=band.evaluate(H);parts=decomposition([a-b for a,b in zip(H,F)],W,rec,S)
      row={a:b for a,b in state.items() if a!='v'};row.update(E_full_eV=eh,E_frozen_eV=ef,delta_full_meV=(eh-e0)*1000,delta_frozen_meV=(ef-e0)*1000,relax_meV=(eh-ef)*1000,first_order_meV=sum(parts.values())*1000,gap_full_eV=gh,gap_frozen_eV=gf,blocks_meV={a:b*1000 for a,b in parts.items()});rows.append(row)
      save(root/'progress.json',dict(states_done=len(rows),states_total=len(states)-2,last=row['kind']));print('STATE',m['id'],sid,k,row['kind'],flush=True)
      if fine and state['angle']==20 and (state['kind']=='pair' or (state['kind']=='global' and state['sign']==1)):
       fe,_,_=fine.evaluate(F);he,_,_=fine.evaluate(H);checks.append(dict(**{a:b for a,b in state.items() if a!='v'},frozen_8_eV=ef,full_8_eV=eh,frozen_12_eV=fe,full_12_eV=he))
    save(root/'statistics.json',dict(model=m['id'],material=mat,structure=sid,meta=meta,zero=zero,rows=rows,k_checks=checks))
    if fine:
     # Check mixed energies after cancellation, not absolute extensive energies.
     checkrows=[]
     for a,b in itertools.product(range(2),repeat=2):
      group=[r for r in checks if r['kind']=='pair' and r['a']==a and r['b']==b]
      if not group:continue
      for source in ['frozen','full']:
       x=sum(r['si']*r['sj']*r[source+'_8_eV'] for r in group)/4*1000/np.deg2rad(20)**2;y=sum(r['si']*r['sj']*r[source+'_12_eV'] for r in group)/4*1000/np.deg2rad(20)**2;change=abs(x-y)/max(abs(y),.01);checkrows.append(dict(kind='pair_K',a=a,b=b,source=source,k8_meV=x,k12_meV=y,relative_change=change,passed=bool(change<.01)))
     f0,_,_=fine.evaluate(H0)
     for r in checks:
      if r['kind']!='global':continue
      for source in ['frozen','full']:
       x=(r[source+'_8_eV']-e0)*1000;y=(r[source+'_12_eV']-f0)*1000;change=abs(x-y)/max(abs(y),.01);checkrows.append(dict(kind='global_delta',source=source,k8_meV=x,k12_meV=y,relative_change=change,passed=bool(change<.01)))
     save(root/'k-check.json',dict(passed=all(r['passed'] for r in checkrows),rows=checkrows))
   t.receipt['manifest']=dict(records=[dict(state_id=r[1],source_id=sid,kind=s['kind']) for r,s in zip(records,states)]);t.hashes.update(prot.hashes);p.shutil.copy2(root/'statistics.json',t.dest/'statistics.json');t.finish();prot.finish();passed=True
   save(root/'completion.json',dict(done=True,phase=phase,model=m['id'],structure=sid,zero_passed=True,raw_deleted=True))
 finally:mon.close(root/'resources.json',passed)

if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
