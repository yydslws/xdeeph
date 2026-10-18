from response_core import *
import local_runtime
import importlib.util
spec=importlib.util.spec_from_file_location('fvf_workflow',C/'workflow.py');workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)
from fast_bands import Bands
workflow.Bands=Bands
original_paths=workflow.paths

def corrected_paths(rec,zero_only=False):
 states,meta=original_paths(rec,zero_only);all_u=directions(rec['magmom'])
 for state in states:
  if state['kind']=='global':
   q=np.deg2rad(state['angle'])*state['sign'];rot=np.array([[np.cos(q),0,np.sin(q)],[0,1,0],[-np.sin(q),0,np.cos(q)]]);state['v']=all_u@rot.T
 if len(sys.argv)>3 and sys.argv[3]=='pilot-global':states=[s for s in states if s['kind'] in ['original','zero','global']]
 meta['global_full_rotates_ligand_moments']=True;meta['frozen_field_definition_unchanged']=True
 return states,meta

def serialize_nonzero(rec,v):
 m=np.asarray(rec['magmom'],np.float64).copy();ix=np.linalg.norm(v,axis=1)>.5;m[ix,2]=np.rad2deg(np.arccos(np.clip(v[ix,2],-1,1)));m[ix,3]=np.rad2deg(np.arctan2(v[ix,1],v[ix,0]));return m
workflow.paths=corrected_paths;workflow.serialize=serialize_nonzero
if __name__=='__main__':workflow.run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
