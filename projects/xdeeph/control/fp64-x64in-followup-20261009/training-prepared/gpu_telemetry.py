"""Record GPU and process identity on the allocated node every 15 seconds."""
import datetime, json, os, subprocess, sys, time
from pathlib import Path

path = Path(sys.argv[1])
with path.open('a', buffering=1) as handle:
    while True:
        record = {'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'job_id':os.environ.get('SLURM_JOB_ID'), 'node':os.environ.get('SLURMD_NODENAME'), 'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
        for key, fields in [('gpu','index,uuid,name,utilization.gpu,memory.used,memory.total'), ('compute-apps','gpu_uuid,pid,process_name,used_gpu_memory')]:
            try:
                result = subprocess.run(['nvidia-smi',f'--query-{key}={fields}','--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
                record[key] = result.stdout.strip()
                if result.returncode: record[key+'_error'] = result.stderr.strip()
            except Exception as error:
                record[key+'_error'] = str(error)
        handle.write(json.dumps(record)+'\n')
        time.sleep(15)
