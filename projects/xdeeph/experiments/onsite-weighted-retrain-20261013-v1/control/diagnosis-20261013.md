# 2026-10-13 只读诊断

## sacct 完整输出

```text
sacct: error: slurm_persist_conn_open: Something happened with the receiving/processing of the persistent connection init message to qdd10nbj06c04:6819: Unable to connect to database
sacct: error: Sending PersistInit msg: Unable to connect to database
sacct: error: Problem talking to the database: Unable to connect to database

exit_code=1
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/train-20559.err 最后 50 行

```text
E1013 04:18:39.478361  910854 slow_operation_alarm.cc:73] 
********************************
[Compiling module jit__fn for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
E1013 04:19:33.509505  910442 slow_operation_alarm.cc:140] The operation took 2m54.031369353s

********************************
[Compiling module jit__fn for GPU] Very slow compile? If you want to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
********************************
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/train-20559.log 最后 50 行

```text
[do] Loading configuration from 
/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/confi
g.toml
[info] Log at 
/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outpu
ts/2026-10-13_03-16-51/deepx.log
[do] Establishing network control ...
[do] Training started! Consult the log file for further details.
[done] Training completed! Farewell~
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/onsite-weight-plan-20563-main.log 最后 50 行

```text

```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/onsite-weight-plan-20563-main.err 最后 50 行

```text
Traceback (most recent call last):
  File "/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/plan_evaluation.py", line 4, in <module>
    done=load(E/'control/train-completion.json');model=Path(done['output'])/'model';points=[]
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/lib.py", line 14, in load
    def load(p):return json.loads(Path(p).read_text())
                                  ^^^^^^^^^^^^^^^^^^^
  File "/share/uv-python/cpython-3.12.12-linux-x86_64-gnu/lib/python3.12/pathlib.py", line 1027, in read_text
    with self.open(mode='r', encoding=encoding, errors=errors) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/uv-python/cpython-3.12.12-linux-x86_64-gnu/lib/python3.12/pathlib.py", line 1013, in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/train-completion.json'
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outputs/2026-10-13_03-16-51/deepx.log 最后 epoch / Use-Best-Epoch

```text
[ 10.13-17:03:13 ] [train] Epoch 661 | Time 65.65 s | Train-Loss 5.633160e-05 | Val-Loss 5.761897e-05 | Scale 0.0009612605790607631
[ 10.13-17:04:49 ] [test] Use-Best-Epoch 661 | Time 95.01 s | Test-Loss 5.757169e-05 | Scale 0.0009612605790607631
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outputs/2026-10-13_03-16-51/model/params/latest.pytree

```text
epoch_1
epoch_132
epoch_198
epoch_264
epoch_330
epoch_396
epoch_462
epoch_528
epoch_594
epoch_66
epoch_660
exists=True
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outputs/2026-10-13_03-16-51/model/params/best.pytree

```text
epoch_661
exists=True
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outputs/2026-10-13_03-16-51/model/states/latest.pytree

```text
epoch_1
epoch_132
epoch_198
epoch_264
epoch_330
epoch_396
epoch_462
epoch_528
epoch_594
epoch_66
epoch_660
exists=True
```

## /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/outputs/2026-10-13_03-16-51/model/states/best.pytree

```text
epoch_661
exists=True
```

## baseline index 10 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 43, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model", "trajectory": "original-seed43", "id": "baseline-NiBr2-G96-long-seed43-epoch594", "kind": "latest", "epoch": 594, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/params/latest.pytree/epoch_594 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/states/latest.pytree/epoch_594 exists=True
```

## baseline 20567_10 log

```text
未找到日志
```

## baseline 20567_10 err

```text
未找到日志
```

## baseline index 11 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 43, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model", "trajectory": "original-seed43", "id": "baseline-NiBr2-G96-long-seed43-epoch660", "kind": "latest", "epoch": 660, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/params/latest.pytree/epoch_660 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/states/latest.pytree/epoch_660 exists=True
```

## baseline 20567_11 log

```text
未找到日志
```

## baseline 20567_11 err

```text
未找到日志
```

## baseline index 12 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch66", "kind": "latest", "epoch": 66, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_66 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_66 exists=True
```

## baseline 20567_12 log

```text
未找到日志
```

## baseline 20567_12 err

```text
未找到日志
```

## baseline index 13 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch132", "kind": "latest", "epoch": 132, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_132 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_132 exists=True
```

## baseline 20567_13 log

```text
未找到日志
```

## baseline 20567_13 err

```text
未找到日志
```

## baseline index 14 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch198", "kind": "latest", "epoch": 198, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_198 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_198 exists=True
```

## baseline 20567_14 log

```text
未找到日志
```

## baseline 20567_14 err

```text
未找到日志
```

## baseline index 15 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch264", "kind": "latest", "epoch": 264, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_264 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_264 exists=True
```

## baseline 20567_15 log

```text
未找到日志
```

## baseline 20567_15 err

```text
未找到日志
```

## baseline index 16 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch330", "kind": "latest", "epoch": 330, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_330 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_330 exists=True
```

## baseline 20567_16 log

```text
未找到日志
```

## baseline 20567_16 err

```text
未找到日志
```

## baseline index 17 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch396", "kind": "latest", "epoch": 396, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_396 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_396 exists=True
```

## baseline 20567_17 log

```text
未找到日志
```

## baseline 20567_17 err

```text
未找到日志
```

## baseline index 18 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch462", "kind": "latest", "epoch": 462, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_462 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_462 exists=True
```

## baseline 20567_18 log

```text
未找到日志
```

## baseline 20567_18 err

```text
未找到日志
```

## baseline index 19 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch528", "kind": "latest", "epoch": 528, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_528 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_528 exists=True
```

## baseline 20567_19 log

```text
未找到日志
```

## baseline 20567_19 err

```text
未找到日志
```

## baseline index 20 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch594", "kind": "latest", "epoch": 594, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_594 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_594 exists=True
```

## baseline 20567_20 log

```text
未找到日志
```

## baseline 20567_20 err

```text
未找到日志
```

## baseline index 21 checkpoint

```text
{"basis": "G96", "stage": "long", "seed": 44, "material": "NiBr2", "source_model": "/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model", "trajectory": "original-seed44", "id": "baseline-NiBr2-G96-long-seed44-epoch660", "kind": "latest", "epoch": 660, "w": 1}
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/params/latest.pytree/epoch_660 exists=True
/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed44/outputs/2026-10-09_13-56-54/model/states/latest.pytree/epoch_660 exists=True
```

## baseline 20567_21 log

```text
未找到日志
```

## baseline 20567_21 err

```text
未找到日志
```

## baseline index 22 checkpoint

```text
{"id": "baseline-NiBr2-existing-G96-epoch147", "material": "NiBr2", "basis": "G96", "stage": "long", "seed": 42, "source_model": "/share/lws/projects/xdeeph/runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long-trajectory-20261007/outputs/2026-10-07_15-51-55/model", "epoch": 147, "kind": "latest", "trajectory": "original-seed42-trajectory", "w": 1}
/share/lws/projects/xdeeph/runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long-trajectory-20261007/outputs/2026-10-07_15-51-55/model/params/latest.pytree/epoch_147 exists=True
/share/lws/projects/xdeeph/runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long-trajectory-20261007/outputs/2026-10-07_15-51-55/model/states/latest.pytree/epoch_147 exists=True
```

## baseline 20567_22 log

```text
未找到日志
```

## baseline 20567_22 err

```text
未找到日志
```

## baseline 10-22 sacct 状态/节点

```text
sacct: error: slurm_persist_conn_open: Something happened with the receiving/processing of the persistent connection init message to qdd10nbj06c04:6819: Unable to connect to database
sacct: error: Sending PersistInit msg: Unable to connect to database
sacct: error: Problem talking to the database: Unable to connect to database

exit_code=1
```

## sinfo 指定节点

```text
NODELIST STATE REASON
qdd10nb24a05g1 down* Not responding
qdd10nb24a06g1 down* Not responding
qdd10nb24a07g1 down* Not responding
qdd10nb24a08g1 down* Not responding

exit_code=0
```

## scontrol 历史训练/plan/baseline 补充证据

```text
scontrol_print_job error: Invalid job id specified

exit_code=1
```

## scontrol 20940（sacct 不可用时的只读补充）

```text
JobId=20940 JobName=smoothness-probe-05
   UserId=lws(1003) GroupId=lws(1004) MCS_label=N/A
   Priority=1 Nice=0 Account=deeph QOS=normal WCKey=*
   JobState=PENDING Reason=ReqNodeNotAvail,_UnavailableNodes:qdd10nb24a05g1 Dependency=(null)
   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A
   SubmitTime=2026-10-13T15:21:17 EligibleTime=2026-10-13T15:21:17
   AccrueTime=2026-10-13T15:21:17
   StartTime=Unknown EndTime=Unknown Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-10-13T21:42:00 Scheduler=Main
   Partition=gpu AllocNode:Sid=qdd10nbj06c04:2759793
   ReqNodeList=qdd10nb24a05g1 ExcNodeList=(null)
   NodeList=
   NumNodes=1 NumCPUs=4 NumTasks=1 CPUs/Task=4 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=4,mem=16G,node=1,billing=4
   AllocTRES=(null)
   Socks/Node=* NtasksPerN:B:S:C=0:0:*:* CoreSpec=*
   MinCPUsNode=4 MinMemoryNode=16G MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-05.sh
   WorkDir=/share/lws/projects/xdeeph
   StdErr=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-05-20940.err
   StdIn=/dev/null
   StdOut=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-05-20940.out
   Power=
   TresPerTask=cpu:4
   


```

## scontrol 20941（sacct 不可用时的只读补充）

```text
JobId=20941 JobName=smoothness-probe-06
   UserId=lws(1003) GroupId=lws(1004) MCS_label=N/A
   Priority=1 Nice=0 Account=deeph QOS=normal WCKey=*
   JobState=PENDING Reason=ReqNodeNotAvail,_UnavailableNodes:qdd10nb24a06g1 Dependency=(null)
   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A
   SubmitTime=2026-10-13T15:21:17 EligibleTime=2026-10-13T15:21:17
   AccrueTime=2026-10-13T15:21:17
   StartTime=Unknown EndTime=Unknown Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-10-13T21:42:00 Scheduler=Main
   Partition=gpu AllocNode:Sid=qdd10nbj06c04:2759793
   ReqNodeList=qdd10nb24a06g1 ExcNodeList=(null)
   NodeList=
   NumNodes=1 NumCPUs=4 NumTasks=1 CPUs/Task=4 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=4,mem=16G,node=1,billing=4
   AllocTRES=(null)
   Socks/Node=* NtasksPerN:B:S:C=0:0:*:* CoreSpec=*
   MinCPUsNode=4 MinMemoryNode=16G MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-06.sh
   WorkDir=/share/lws/projects/xdeeph
   StdErr=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-06-20941.err
   StdIn=/dev/null
   StdOut=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-06-20941.out
   Power=
   TresPerTask=cpu:4
   


```

## scontrol 20942（sacct 不可用时的只读补充）

```text
JobId=20942 JobName=smoothness-probe-07
   UserId=lws(1003) GroupId=lws(1004) MCS_label=N/A
   Priority=1 Nice=0 Account=deeph QOS=normal WCKey=*
   JobState=PENDING Reason=ReqNodeNotAvail,_UnavailableNodes:qdd10nb24a07g1 Dependency=(null)
   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A
   SubmitTime=2026-10-13T15:21:17 EligibleTime=2026-10-13T15:21:17
   AccrueTime=2026-10-13T15:21:17
   StartTime=Unknown EndTime=Unknown Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-10-13T21:42:00 Scheduler=Main
   Partition=gpu AllocNode:Sid=qdd10nbj06c04:2759793
   ReqNodeList=qdd10nb24a07g1 ExcNodeList=(null)
   NodeList=
   NumNodes=1 NumCPUs=4 NumTasks=1 CPUs/Task=4 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=4,mem=16G,node=1,billing=4
   AllocTRES=(null)
   Socks/Node=* NtasksPerN:B:S:C=0:0:*:* CoreSpec=*
   MinCPUsNode=4 MinMemoryNode=16G MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-07.sh
   WorkDir=/share/lws/projects/xdeeph
   StdErr=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-07-20942.err
   StdIn=/dev/null
   StdOut=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-07-20942.out
   Power=
   TresPerTask=cpu:4
   


```

## scontrol 20943（sacct 不可用时的只读补充）

```text
JobId=20943 JobName=smoothness-probe-08
   UserId=lws(1003) GroupId=lws(1004) MCS_label=N/A
   Priority=1 Nice=0 Account=deeph QOS=normal WCKey=*
   JobState=PENDING Reason=ReqNodeNotAvail,_UnavailableNodes:qdd10nb24a08g1 Dependency=(null)
   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A
   SubmitTime=2026-10-13T15:21:17 EligibleTime=2026-10-13T15:21:17
   AccrueTime=2026-10-13T15:21:17
   StartTime=Unknown EndTime=Unknown Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-10-13T21:42:00 Scheduler=Main
   Partition=gpu AllocNode:Sid=qdd10nbj06c04:2759793
   ReqNodeList=qdd10nb24a08g1 ExcNodeList=(null)
   NodeList=
   NumNodes=1 NumCPUs=4 NumTasks=1 CPUs/Task=4 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=4,mem=16G,node=1,billing=4
   AllocTRES=(null)
   Socks/Node=* NtasksPerN:B:S:C=0:0:*:* CoreSpec=*
   MinCPUsNode=4 MinMemoryNode=16G MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-08.sh
   WorkDir=/share/lws/projects/xdeeph
   StdErr=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-08-20943.err
   StdIn=/dev/null
   StdOut=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-08-20943.out
   Power=
   TresPerTask=cpu:4
   


```

## /share/lws/slurm/onsite-weight-train-20559.out 最后 50 行

```text

file_bytes=0
```

## /share/lws/slurm/onsite-weight-train-20559.err 最后 50 行

```text

file_bytes=0
```

## /share/lws/slurm/onsite-weight-plan-20563.out 最后 50 行

```text

file_bytes=0
```

## /share/lws/slurm/onsite-weight-plan-20563.err 最后 50 行

```text

file_bytes=0
```

## /share/lws/slurm/onsite-weight-baseline-20567.out 最后 30 行

```text

file_bytes=0
```

## /share/lws/slurm/onsite-weight-baseline-20567.err 最后 30 行

```text

file_bytes=0
```

## baseline 10-22 逐项缺失结果核对

```text
20567_10: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_11: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_12: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_13: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_14: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_15: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_16: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_17: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_18: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_19: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_20: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_21: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
20567_22: application log/err absent; metrics directory=False; space registration directory=False; params/states both exist; historical state/node unknown because sacct unavailable.
```

## sacct 最后重试完整输出

```text
sacct: error: slurm_persist_conn_open: Something happened with the receiving/processing of the persistent connection init message to qdd10nbj06c04:6819: Unable to connect to database
sacct: error: Sending PersistInit msg: Unable to connect to database
sacct: error: Problem talking to the database: Unable to connect to database

exit_code=1
```

## 停止时 squeue -u lws

```text
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
             20943       gpu smoothne      lws PD       0:00      1 (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a08g1)
             20942       gpu smoothne      lws PD       0:00      1 (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a07g1)
             20941       gpu smoothne      lws PD       0:00      1 (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a06g1)
             20940       gpu smoothne      lws PD       0:00      1 (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a05g1)
             20569       gpu onsite-w      lws PD       0:00      1 (DependencyNeverSatisfied)
      20565_[0-10]       gpu onsite-w      lws PD       0:00      1 (DependencyNeverSatisfied)

```

## 结论及停止理由

- 文件证据确认训练正常完成：最后训练 epoch=661，Use-Best-Epoch=661，best 的 params/states 均有 epoch_661；latest 的 params/states 均有 epoch_66,132,198,264,330,396,462,528,594,660 十个周期 checkpoint，另有 epoch_1，合计 11 个。
- plan 20563 的确切直接失败原因：读取 control/train-completion.json 时 FileNotFoundError。原 train.py 直接 cli()，后续完成记录不存在，训练正常结束，现象符合 SystemExit(0) 假说；但 accounting 数据库连接失败，无法确认训练退出码，不能把推测记为已完全验证。
- 新发现的第二个 plan 问题：plan_evaluation.py 遍历全部 latest epoch_*，随后断言 latest 数量等于 10；现有 11 个目录将使补记录后的 plan 仍然失败。epoch_1 是额外初始 checkpoint，不是缺失周期 checkpoint。未改动或删除任何 checkpoint。
- baseline 10–22 的对应 params 和 states 全部存在，排除所指 checkpoint 目录缺失；其各自应用 .log/.err、metrics 和 control/space 登记均不存在；站点共用 baseline .out/.err 为空。由于 sacct 不可用、历史 job 已不在 scontrol，无法确定各任务历史状态、节点和失败原因，不能推定为节点故障或其他暂时性问题。
- 05–08 节点全部 down*，原因 Not responding。scontrol 验证 20940–20943 的 JobName 分别为 smoothness-probe-05/06/07/08；用户要求的 sacct 验证仍无法完成。
- 按任务一“若诊断和推测不符，停在这里”的要求，发现 latest 计数与原 plan 假设不符且 baseline 原因无法核实，本轮停在诊断。任务二至四未执行：未补完成记录、未修改 train.py、未取消任何作业、未提交任何作业；因此没有 resubmission-20261013.json。未训练、未申请 GPU，原训练输出、配置、split、checkpoint 和判读规则未改动。

## 经用户更正授权后的执行

已补 train-completion.json 和 normalization-runtime.json；finish_train.py 只含原 cli() 后 bookkeeping，同样 split/Use-Best-Epoch 断言，不导入或调用训练 CLI。train.py 捕获成功 SystemExit，非零退出仍抛出。plan 跳过初始 epoch_1，保留目录及其余断言，说明保存到 checkpoints-note.txt。baseline 10–22 按用户明确指定的暂时性失败重交，未跳过点。指定 6 个作业经 squeue 名称核对后取消，取消后队列为空。plan 21889 已成功生成 11 点；evaluation 21890（0–10，afterok:21889），baseline 21891（10–22，无依赖），summary 21892（afterok:21890:21891）。全部 8 核/64G、--gres=none、CPU 环境，不设数组并发限制。stats-only/实测峰值加50%/90秒重查逻辑未改。

提交后发现 evaluation 21890_10 在 qdd10nb24a01g1 启动时 FAILED（ExitCode=0:53，RaisedSignal:53）；21890_9 已不在队列且 scontrol 查不到，状态未确认；详情保存在 resubmission-20261013.json，未取消或改动任何其他作业。这意味着 summary 的 afterok 链仍有失败风险，当前不能宣称全链正常。

## 2026-10-14 空间登记修复与重交

Reservation 仅在门锁临界区确认空间足够后创建、锁定并写入登记；等待者不占额度，无法解析的已锁登记计0并记录 unreadable_locked_file。门槛和90秒间隔不变。四进程隔离测试通过，脚本和输出保存 reservation-test-20261014。evaluation 9/10 应用日志均不存在；10 Slurm 记录为节点01启动即 FAILED signal53，9历史状态未知；本次避开节点01。仅取消旧数组未完成且仍在队列的14个任务和21892；已完成点保留。旧共享登记移入space-stale-20261014，删除节点10的14个已取消任务空登记文件，无推理scratch需清理。重交weighted 21920 下标1,2,3,4,6,9,10，baseline 21921 下标14–22，summary 21922 依赖afterok:21920:21921；8核64G CPU，无GPU、无限流。提交后核对节点09获准5个、节点10获准4个、等待7个，无解析异常事件，空间互锁已解除。详情resubmission-20261014.json和reservation-verification-20261014.json。
