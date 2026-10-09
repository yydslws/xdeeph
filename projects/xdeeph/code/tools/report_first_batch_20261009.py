"""Read-only training snapshot with GPU telemetry and steady-epoch ETA."""
import csv, datetime, json, re, statistics, subprocess
from pathlib import Path

ROOT = Path('/share/lws/projects/xdeeph')
OUT = ROOT/'control/fp64-x64in-followup-20261009/training-prepared'
TZ = datetime.timezone(datetime.timedelta(hours=8))

def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    plan = json.loads((OUT/'plan.json').read_text())
    rows = []
    for job in plan['jobs']:
        if job['batch'] != 1:
            continue
        dest = Path(job['config']).parent
        status = subprocess.run(['scontrol','show','job',job['job_id'],'-o'],text=True,capture_output=True)
        (dest/'slurm-performance-snapshot.txt').write_text(status.stdout+status.stderr)
        state = re.search(r'JobState=(\S+)',status.stdout)
        records = [json.loads(line) for line in (dest/'gpu-telemetry.jsonl').read_text().splitlines()]
        recent = [r for r in records if (now-datetime.datetime.fromisoformat(r['timestamp'])).total_seconds() <= 300]
        samples = []
        for record in recent:
            for line in record.get('gpu','').splitlines():
                fields = next(csv.reader([line],skipinitialspace=True))
                if len(fields) == 6:
                    samples.append({'timestamp':record['timestamp'],'gpu_uuid':fields[1],'name':fields[2],'utilization_percent':float(fields[3]),'memory_used_MiB':float(fields[4]),'memory_total_MiB':float(fields[5])})
        logs = list((dest/'outputs').glob('*/deepx.log'))
        assert len(logs) == 1
        text = logs[0].read_text()
        epochs = [(int(e),float(t)) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',text)]
        # First epoch includes JIT; choose up to five most recent completed epochs.
        steady = [(e,t) for e,t in epochs if e > 1][-5:]
        median = statistics.median(t for e,t in steady) if steady else None
        current = max((e for e,t in epochs),default=0)
        stamped = [(int(e),datetime.datetime(now.astimezone(TZ).year,int(month),int(day),int(hour),int(minute),int(second),tzinfo=TZ)) for month,day,hour,minute,second,e in re.findall(r'\[\s*(\d+)\.(\d+)-(\d+):(\d+):(\d+)\s*\]\s*\[train\]\s*Epoch\s+(\d+)\s*\|',text)]
        wall_intervals = [(later-earlier).total_seconds() for (e0,earlier),(e1,later) in zip(stamped,stamped[1:]) if e1==e0+1][-5:]
        wall_median = statistics.median(wall_intervals) if wall_intervals else None
        eta = stamped[-1][1]+datetime.timedelta(seconds=(job['expected_final_epoch']-current)*wall_median) if wall_median else None
        split = list((dest/'outputs').glob('*/dataset_split.json'))
        split_ok = len(split)==1 and json.loads(split[0].read_text())==json.loads((dest/'dataset_split.json').read_text())
        assert split_ok
        row = {'name':job['name'],'job_id':job['job_id'],'state':state.group(1) if state else 'UNKNOWN','node':records[-1]['node'],'gpu_uuid':samples[-1]['gpu_uuid'] if samples else None,'GPU':samples[-1]['name'] if samples else None,'sampling_window_seconds':300,'sample_count':len(samples),'utilization_mean_percent':statistics.mean(r['utilization_percent'] for r in samples) if samples else None,'utilization_range_percent':[min(r['utilization_percent'] for r in samples),max(r['utilization_percent'] for r in samples)] if samples else None,'memory_mean_GiB':statistics.mean(r['memory_used_MiB'] for r in samples)/1024 if samples else None,'memory_latest_GiB':samples[-1]['memory_used_MiB']/1024 if samples else None,'memory_total_GiB':samples[-1]['memory_total_MiB']/1024 if samples else None,'latest_completed_epoch':current,'expected_final_epoch':job['expected_final_epoch'],'first_epoch_seconds':epochs[0][1] if epochs else None,'steady_completed_epochs':steady,'median_epoch_seconds':median,'reference_epoch_seconds':job['reference_epoch_seconds'],'estimated_completion_Asia_Shanghai':eta.astimezone(TZ).isoformat() if eta else None,'estimate_note':'Uses last up to five completed epochs excluding epoch 1, plus historical stopping epoch. ETA uncertainty includes current partial epoch, checkpoints and seed-dependent stopping. JAX reserves 90% GPU memory; nvidia-smi shows reservation, not peak live tensors.','runtime_split_verified':split_ok,'log':str(logs[0])}
        rows.append(row)
        row['median_wall_seconds_between_epochs'] = wall_median
        row['estimate_note'] = 'ETA uses the latest completed epoch timestamp plus median wall time between the last five epochs, including validation/checkpoint overhead, and historical stopping epoch. Remaining uncertainty includes seed-dependent stopping and throughput changes. JAX reserves 90% GPU memory; nvidia-smi shows reservation, not peak live tensors.'
    report = {'reported_at':now.astimezone(TZ).isoformat(),'jobs':rows,'second_batch_submitted':False}
    (OUT/'first-batch-performance.json').write_text(json.dumps(report,indent=2)+'\n')
    lines = ['# First-batch performance snapshot','','Reported at '+report['reported_at']+'. GPU statistics cover the previous five minutes at 15-second intervals. Each job uses one distinct GPU; no dependency.','','| Job | Name | State | GPU mean (range) | Memory GiB | Completed epoch | Median s/epoch | Estimated finish, Asia/Shanghai |','|---|---|---|---|---|---|---|---|']
    for r in rows:
        util = f"{r['utilization_mean_percent']:.1f}% ({r['utilization_range_percent'][0]:.0f}–{r['utilization_range_percent'][1]:.0f}%)" if r['sample_count'] else 'unavailable'
        memory = f"{r['memory_latest_GiB']:.2f}/{r['memory_total_GiB']:.2f}" if r['sample_count'] else 'unavailable'
        timing = f"{r['median_epoch_seconds']:.2f}" if r['median_epoch_seconds'] else 'not yet measured'
        lines.append(f"| {r['job_id']} | {r['name']} | {r['state']} | {util} | {memory} | {r['latest_completed_epoch']}/{r['expected_final_epoch']} | {timing} | {r['estimated_completion_Asia_Shanghai'] or 'not yet measurable'} |")
    lines += ['',rows[0]['estimate_note'],'','Second batch: eight configurations prepared and checked; none submitted. Cancelled seed42 long entries remain excluded. All four runtime splits match the requested saved split in membership and ordering. NiBr2 fixed-filling 288 CPU correction is complete in results/NiBr2/physical-scale-fp64-20261009/fixed-filling-288/results.md.']
    (OUT/'first-batch-performance.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
