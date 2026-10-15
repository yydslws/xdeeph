import io,urllib.request,json,time,zipfile,pathlib,csv,collections,traceback
O=pathlib.Path(__file__).resolve().parent
stats={'started':time.time(),'api_bytes':json.loads((O/'network-check.json').read_text())['bytes'],'range_bytes':0,'requests':[]}
class Remote(io.RawIOBase):
 def __init__(self,url):
  self.url=url; self.pos=0;self.cache=b'';self.start=0
  b,total=self.get(0,0);self.size=total
 def get(self,a,b):
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'})
  with urllib.request.urlopen(req,timeout=90) as r:
   cr=r.headers.get('Content-Range','')
   if r.status!=206:raise RuntimeError(f'Range unsupported: HTTP {r.status}, Content-Range={cr!r}; body not read')
   if not cr.startswith(f'bytes {a}-'):raise RuntimeError(f'Invalid Range response: {cr!r}, expected start {a}')
   data=r.read(b-a+2)
   stats['range_bytes']+=len(data);stats['requests'].append({'start':a,'end':b,'received':len(data),'content_range':cr,'url':r.url})
   if len(data)!=b-a+1:raise RuntimeError('Range response length mismatch')
   return data,int(cr.split('/')[-1])
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,n,w=0):
  self.pos=n if w==0 else self.pos+n if w==1 else self.size+n
  if self.pos<0:raise ValueError('negative seek')
  return self.pos
 def read(self,n=-1):
  n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
  if n<=0:return b''
  if not (self.start<=self.pos and self.pos+n<=self.start+len(self.cache)):
   self.start=self.pos;self.cache,_=self.get(self.pos,min(self.size-1,self.pos+max(n,65536)-1))
  v=self.cache[self.pos-self.start:self.pos-self.start+n];self.pos+=len(v);return v
try:
 records=json.loads((O/'record.json').read_text()); summaries={}; budget=0
 for material,f in zip(['CrI3','NiBr2'],records['files']):
  assert material in f['key']
  remote=Remote(f['links']['self']);assert remote.size==f['size']
  with zipfile.ZipFile(remote) as z:
   entries=z.infolist(); files=[e for e in entries if not e.is_dir()]
   groups=collections.defaultdict(list)
   for e in files:groups[str(pathlib.PurePosixPath(e.filename).parent)].append(e)
   # A structure folder is identified by its geometry files.
   structures=[p for p,es in groups.items() if any(pathlib.PurePosixPath(e.filename).name=='lat.dat' for e in es)]
   if not structures:raise RuntimeError('No structure folder with lat.dat')
   rows=[]
   for name in sorted(set(pathlib.PurePosixPath(e.filename).name for e in files)):
    es=[e for e in files if pathlib.PurePosixPath(e.filename).name==name]
    rows.append({'filename':name,'entry_count':len(es),'structure_folder_count':len({str(pathlib.PurePosixPath(e.filename).parent) for e in es}&set(structures)),'compressed_bytes':sum(e.compress_size for e in es),'uncompressed_bytes':sum(e.file_size for e in es),'special':any(t in name.lower() for t in ['overlap','hamiltonian','rh.h5','.scfout','.dat','info.json','mag','spin'])})
   with (O/f'zip-listing-{material}.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
   with (O/'zip-entries-sample.txt').open('a') as out:
    out.write(f'\n{material}\n');out.writelines(f'{e.filename}\t{e.compress_size}\t{e.file_size}\n' for e in entries[:50])
   folder=structures[0];selected=groups[folder];budget+=sum(e.compress_size for e in selected)
   if budget>300_000_000:raise RuntimeError(f'Sample compressed budget exceeded: {budget}')
   if sum(e.file_size for e in selected)>850_000_000:raise RuntimeError('Sample disk budget exceeded')
   target=O/'sample'/material/pathlib.PurePosixPath(folder).name;target.mkdir(parents=True,exist_ok=True)
   for e in selected:
    dst=target/pathlib.PurePosixPath(e.filename).name
    with z.open(e) as src,dst.open('xb') as out:
     while b:=src.read(1024*1024):out.write(b)
   summaries[material]={'entries':len(entries),'file_entries':len(files),'top_level':dict(collections.Counter(e.filename.split('/')[0] for e in entries)),'structure_folders':len(structures),'sample_folder':folder,'sample_path':str(target),'sample_compressed_bytes':sum(e.compress_size for e in selected),'sample_uncompressed_bytes':sum(e.file_size for e in selected),'files_per_structure_min':min(len(groups[p]) for p in structures),'files_per_structure_max':max(len(groups[p]) for p in structures),'overlap_files':[r for r in rows if 'overlap' in r['filename'].lower()]}
   (O/'archive-summary.json').write_text(json.dumps(summaries,indent=2))
   print(json.dumps(summaries[material]),flush=True)
 stats['success']=True
except Exception:
 stats['success']=False;stats['error']=traceback.format_exc();print(stats['error'],flush=True)
finally:
 stats['seconds']=time.time()-stats['started'];(O/'transfer.json').write_text(json.dumps(stats,indent=2))
