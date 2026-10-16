import urllib.request, urllib.error, json, time, resource, socket, pathlib, os, sys
O=pathlib.Path(__file__).resolve().parent
t=time.monotonic()
r={'node':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID'),'url':'https://cloud.tsinghua.edu.cn/f/53b2c86b785442ae8916/?dl=1','requests':[]}
for method,headers in [('HEAD',{}),('GET',{'Range':'bytes=0-0','Accept-Encoding':'identity'})]:
 try:
  req=urllib.request.Request(r['url'],headers=headers,method=method)
  try: response=urllib.request.urlopen(req,timeout=40)
  except urllib.error.HTTPError as e: response=e
  with response as f:
   item={'method':method,'status':f.status,'final_url':f.url,'headers':dict(f.headers)}
   # Never consume a 200 archive body. A non-range response may be an HTML landing page.
   if method=='GET' and (f.status==206 or 'text/' in f.headers.get('Content-Type','')):
    body=f.read(65536); item['body_bytes_read']=len(body)
    (O/(sys.argv[1]+'-response.bin' if len(sys.argv)>1 else 'pilot-response.bin')).write_bytes(body)
   r['requests'].append(item)
 except Exception as e: r['requests'].append({'method':method,'error':repr(e)})
r['seconds']=time.monotonic()-t
r['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r['output_bytes']=sum(p.stat().st_size for p in O.iterdir() if p.is_file())
(O/(sys.argv[1]+'.json' if len(sys.argv)>1 else 'pilot.json')).write_text(json.dumps(r,indent=2,ensure_ascii=False))
print(json.dumps(r,indent=2,ensure_ascii=False),flush=True)
