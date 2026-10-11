import os,json,pwd
from pathlib import Path
B=Path(__file__).resolve().parent;rows=[];denied=0;readable=0
for process in Path('/proc').iterdir():
 if not process.name.isdigit():continue
 try:fds=list((process/'fd').iterdir());readable+=1
 except PermissionError:denied+=1;continue
 except FileNotFoundError:continue
 for fd in fds:
  try:
   target=os.readlink(fd)
   if '(deleted)' not in target or not target.startswith('/share/'):continue
   st=fd.stat();rows.append(dict(pid=int(process.name),fd=fd.name,target=target,bytes=st.st_size,user=pwd.getpwuid(process.stat().st_uid).pw_name,command=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')))
  except (PermissionError,FileNotFoundError,ProcessLookupError):continue
(B/'space/open-deleted-pilot-node.json').write_text(json.dumps(dict(entries=rows,readable_processes=readable,permission_denied_processes=denied,scope='current host only; other compute nodes not visible'),indent=2)+'\n')
