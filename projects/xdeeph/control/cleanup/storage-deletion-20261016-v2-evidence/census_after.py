import os,stat,time,json,datetime
from pathlib import Path
E=Path(__file__).parent;stack=['/share/lws'];seen=set();total=logical=count=unique=dirs=links=0;errors=[];start=time.time()
while stack:
 p=stack.pop();dirs+=1
 try:
  with os.scandir(p) as it:
   for e in it:
    try:
     st=e.stat(follow_symlinks=False)
     if stat.S_ISDIR(st.st_mode):stack.append(e.path)
     elif stat.S_ISREG(st.st_mode):
      count+=1;sz=st.st_blocks*512;total+=sz;logical+=st.st_size;k=(st.st_dev,st.st_ino)
      if st.st_nlink<=1 or k not in seen:unique+=sz
      if st.st_nlink>1:seen.add(k)
      if count%100000==0:print(count,'files',round(total/2**30,3),'GiB',round(time.time()-start),'sec',flush=True)
     elif stat.S_ISLNK(st.st_mode):links+=1
    except OSError as ex:errors.append([e.path,str(ex)])
 except OSError as ex:errors.append([p,str(ex)])
result=dict(allocated_bytes=total,logical_bytes=logical,files=count,unique_allocated_bytes=unique,directories=dirs,symlinks=links,seconds=time.time()-start,errors=errors,time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='全/share/lws，包括本轮cleanup新文件；不追踪符号链接，不含目录元数据；其它作业继续写入')
(E/'totals.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('CENSUS DONE',json.dumps(result,ensure_ascii=False),flush=True)
