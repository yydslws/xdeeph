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
