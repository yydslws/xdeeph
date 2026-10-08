from pathlib import Path
import sys,os,json,zipfile,shlex,shutil,tomllib
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
from evaluation.a3_fp64 import infer_config,job_script
from evaluation.fp64_noise_validation import merge_graph
from evaluation.spectral_s2 import RUNTIME_PYTHON,PYTHON,submit_script,write_graph
from evaluation.smoothness import noise_source as ns
from evaluation import spectral_jitter as jitter
from evaluation.directional_benchmark_inputs import from_cartesian,rotate_in_plane
SCRIPT=Path(__file__).resolve();OUT=SCRIPT.parent
TARGETS=[('CrI3','capacity-scan-gaussian-n160'),('CrI3','capacity-scan-gaussian-n160-long'),('NiBr2','capacity-scan-gaussian-n96'),('NiBr2','capacity-scan-gaussian-n96-long')]

def job(directory,material,run,model,graph,dataset,cache_source,name):
    config=infer_config(directory,material,run,model,graph,dataset)
    cache=directory/'jax-cache';shutil.copytree(cache_source,cache)
    command=shlex.join([RUNTIME_PYTHON,str(ns.SCRIPT),'infer','--config',str(config),'--receipt',str(directory/'runtime.json')])
    script=job_script(directory,name,command,cache)
    if material=='NiBr2':script.write_text(script.read_text().replace('qdd10nb24a10g1','qdd10nb24a04g1').replace('--cpus-per-task=4','--cpus-per-task=8'))
    return script

def scaling_submit():
    assert (OUT/'step2-complete.json').exists()
    jobs=[]
    for mat,run in TARGETS:
        oldout=ROOT/'results'/mat/'se-taylor-v1-fp64'/run;old=read(oldout/'manifest.json');folder=OUT/'scaling'/mat/run;groups=[];manifests=[]
        for lam in (.25,.5,1.,2.,4.):
            tag='lambda-'+str(lam).replace('.','p');m=read(ROOT/'experiments/a2-step-scaling'/mat/tag/'manifest.json');group=[]
            # Include all prepared states, retaining their original physical payloads.
            for profile in ('zero','perturbations'):
                groups.append((Path(m['profiles'][profile]['graph_path']),[(i,dict(r,state_id=tag+'__'+r['state_id'],profile=profile,lambda_value=lam,original_state_id=r['state_id'])) for i,r in enumerate(m['profiles'][profile]['records'])]))
            manifests.append(m)
        dataset=mat+'-mechanism-a2';graph=folder/'inputs/combined/graph'/f'{dataset}.infer-{old["graph_type"]}.memory.npz';rec=merge_graph(graph,groups)
        m={**old,'material':mat,'combined_graph':str(graph),'combined_records':rec,'metric_version':'a2-step-scaling-fp64-v1','source_metric_version':old['metric_version'],'scales':manifests,'job_dir':str(folder/'job')}
        save_json(folder/'manifest.json',m)
        script=job(folder/'job',mat,run,old['runtime_model'],graph,dataset,oldout/'jax-cache','mechanism-a2-'+mat+'-'+run)
        jid=submit_script(script);jobs.append({'material':mat,'run_id':run,'job_id':jid,'folder':str(folder),'states':420});save_json(OUT/'scaling-submission.json',jobs)
        print(jobs[-1],flush=True)

def scaling_analyze():
    results=[];dirs=[]
    for j in read(OUT/'scaling-submission.json'):
        folder=Path(j['folder']);m=read(folder/'manifest.json');assert read(folder/'job/runtime.json')['jax_enable_x64']
        for lm in m['scales']:
            tag='lambda-'+str(lm['lambda']).replace('.','p')
            sub={**m,'combined_records':[r for r in m['combined_records'] if r['lambda_value']==lm['lambda']]}
            # load uses combined graph indices; retain full records until inside direction selection.
            allrec=m['combined_records'];sub['combined_records']=allrec
            # Unique synthetic source IDs select one lambda without changing graph indexing.
            sub['combined_records']=[dict(r,source_id=r['source_id'] if r['lambda_value']==lm['lambda'] else 'excluded-'+r['source_id']) for r in allrec]
            vals=[]
            for st in m['structures']:
                for dr,v,s,a,vec,where in load(sub,st['structure_id']):
                    v=v[:,where['full_canonical']];res,_,_=fit(v,s);R=float(np.linalg.norm(res));D=R/(np.linalg.norm(v)+1e-12)
                    vals.append((D,R));dirs.append({'material':j['material'],'run_id':j['run_id'],'lambda':lm['lambda'],'structure_id':st['structure_id'],'direction':dr,'DTR':D,'R':R})
            results.append({'material':j['material'],'run_id':j['run_id'],'lambda':lm['lambda'],'DTR':float(np.mean([v[0] for v in vals])),'R':float(np.mean([v[1] for v in vals]))})
    write_csv(OUT/'scaling-directions.csv',dirs);write_csv(OUT/'scaling-models.csv',results)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.8));slopes=[]
    for mat,run in TARGETS:
        r=[r for r in results if (r['material'],r['run_id'])==(mat,run)];x=np.array([v['lambda'] for v in r]);row={'material':mat,'run_id':run}
        for ax,key in zip(axes,('DTR','R')):
            y=np.array([v[key] for v in r]);p=np.polyfit(np.log(x),np.log(y),1);pred=np.polyval(p,np.log(x));ss=1-np.sum((np.log(y)-pred)**2)/np.sum((np.log(y)-np.mean(np.log(y)))**2)
            row[key+'_slope']=float(p[0]);row[key+'_log_fit_R_squared']=float(ss);row[key+'_adjacent_slopes']=json.dumps((np.diff(np.log(y))/np.diff(np.log(x))).tolist())
            ax.loglog(x,y,'o-',label=f'{mat} {"long" if run.endswith("long") else "short"} (p={p[0]:.3f})');ax.set(xlabel='lambda',ylabel=key);ax.grid(which='both',alpha=.25);ax.legend(fontsize=8)
        slopes.append(row)
    fig.tight_layout();fig.savefig(OUT/'scaling-loglog.png',dpi=180);fig.savefig(OUT/'scaling-loglog.pdf');plt.close(fig);write_csv(OUT/'scaling-slopes.csv',slopes)
    save_json(OUT/'step3-complete.json',{'models':4,'scales':5,'predictions':1680,'R_definition':'mean of eight raw cubic residual Frobenius norms','slopes':slopes});print(json.dumps(slopes,indent=2))

def crossing_submit():
    assert (OUT/'step3-complete.json').exists()
    base=jitter.source_manifest();target=base['target_index'];folder=OUT/'crossing';records=[];moments=[];edgeinfo=[];audit=[]
    with zipfile.ZipFile(base['graph']) as z:
        original=npy(z,'0:magmom.npy');vectors=to_cartesian(original);radial=vectors[target]/np.linalg.norm(vectors[target]);tangent=np.array(base['tangent_1']);keys=npy(z,'0:edge_key.npy');ei=npy(z,'0:edge_index.npy');pos=npy(z,'0:pos.npy');lattice=npy(z,'0:lattice.npy').reshape(3,3);species=npy(z,'0:x.npy').reshape(len(pos),-1)[:,0]
        can=partitions(ei,npy(z,'0:edge_attr.npy'),keys)['full_canonical'];pairs=species[ei]
        bb=np.flatnonzero(can&(pairs[0]==35)&(pairs[1]==35));bn=np.flatnonzero(can&(((pairs[0]==35)&(pairs[1]==28))|((pairs[0]==28)&(pairs[1]==35)))&(ei[0]!=target)&(ei[1]!=target))
        # Deterministic controls: highest previous excess Br-Br; first canonical non-target Br-Ni.
        bb_edge=473 if 473 in bb else int(bb[0]);bn_edge=int(bn[0])
        for edge,kind in [(280,'target-Br-Ni'),(278,'target-Br-Ni'),(bb_edge,'control-Br-Br'),(bn_edge,'control-nontarget-Br-Ni')]:
            i,j=ei[:,edge];bond=pos[j]+keys[edge,:3]@lattice-pos[i];A=radial@bond;B=tangent@bond;assert np.hypot(A,B)>1e-12
            root=float(np.rad2deg(np.arctan2(-A,B))%180);roots=[root,root+180]
            edgeinfo.append({'edge':edge,'kind':kind,'atom_i':int(i),'atom_j':int(j),'target_index':target,'bond':bond.tolist(),'theta_stars_deg':roots,'dot_at_roots':[float(rotate_in_plane(vectors[target],tangent,t)@bond) for t in roots]})
            for k,theta in enumerate(roots):
                for width,step,label in [(1.,.02,'coarse'),(.01,.0002,'fine')]:
                    for n,delta in enumerate(np.linspace(-width,width,101)):
                        angle=theta+delta;changed=vectors.copy();changed[target]=rotate_in_plane(vectors[target],tangent,angle);converted=from_cartesian(original,changed);moment=original.copy();moment[target,2:4]=converted[target,2:4];moments.append(moment)
                        actual=to_cartesian(moment)[target];ang=float(np.rad2deg(np.arctan2(actual@tangent,actual@radial)));ang+=360*round((angle-ang)/360)
                        rec={'state_id':f'256__edge{edge}-root{k}-{label}-{n:03d}','edge':edge,'kind':kind,'root_index':k,'theta_star':theta,'scale':label,'delta_deg':float(delta),'requested_angle_deg':angle,'serialized_angle_deg':ang,'serialized_out_of_plane_moment':float(actual@np.cross(radial,tangent)),'cartesian_quantization_error_norm':float(np.linalg.norm(actual-changed[target])),'serialized_bond_angle_deg':float(np.rad2deg(np.arccos(np.clip(actual@bond/np.linalg.norm(actual)/np.linalg.norm(bond),-1,1))))};records.append(rec)
        graph=folder/'inputs/combined/graph/NiBr2-perpendicular-crossing.infer-HSwithM.memory.npz';write_graph(graph,z,0,records,moments)
    save_json(folder/'manifest.json',{'source':base,'graph':str(graph),'graph_sha256':file_sha256(graph),'records':records,'edges':edgeinfo,'states':len(records),'precision':'fp64','batch_size':1,'repeats':1});write_csv(folder/'input-audit.csv',records)
    oldout=ROOT/'results/NiBr2/se-taylor-v1-fp64'/jitter.MODEL
    script=job(folder/'job','NiBr2',jitter.MODEL,base['runtime_model_path'],graph,'NiBr2-perpendicular-crossing',oldout/'jax-cache','mechanism-perpendicular-crossing');jid=submit_script(script);save_json(OUT/'crossing-submission.json',{'job_id':jid,'states':len(records)});print(jid,edgeinfo,flush=True)

if __name__=='__main__':globals()[sys.argv[1]]()
