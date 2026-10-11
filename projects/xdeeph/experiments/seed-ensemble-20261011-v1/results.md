判读标准已在 control/predeclared.json 固定：long 的平均预测DTR/单seed几何平均更低且接近0.577、short接近1，支持long新增毛刺是seed随机噪声。同时看R和S，物理量必须从平均H重新算。

推理复用 storage-slim-20261011/v2，stats-only，N3 fp64、bs1、float64磁矩、complex128输出、CPU。全量用4个节点，每节点至多4个本实验推理任务，总计最多16并行（训练依赖未结束时最多8并行）；本地空间不足拒绝启动，不向/share回退。原始输出只在本地，成功统计校验后删除；失败留本地，不复制到/share。

本报告只把20结构全完成的组合计为完成；pilot不是全量结果。粗估从当前起还需12–24小时，训练和排队可能延长。

并行计划：{"ready_tasks": 122, "dependent_tasks": 160, "layout": {"nodes": {"qdd10nb24a02g1": {"slots": 4, "ready_slots": 2, "dependent_slots": 2, "free_GiB": 162.5876235961914}, "qdd10nb24a03g1": {"slots": 4, "ready_slots": 2, "dependent_slots": 2, "free_GiB": 124.55550003051758}, "qdd10nb24a04g1": {"slots": 4, "ready_slots": 2, "dependent_slots": 2, "free_GiB": 126.33838653564453}, "qdd10nb24a09g1": {"slots": 4, "ready_slots": 2, "dependent_slots": 2, "free_GiB": 120.95417404174805}}, "max_simultaneous": 16, "max_ready_before_training_completion": 8, "wide_local_peak_GiB": 18, "mechanism_local_peak_GiB": 20, "slot_reservation_GiB": 22, "headroom_GiB": 4, "storage_mode": "stats-only", "cpu_model": "INTEL(R) XEON(R) GOLD 6530", "excluded_nodes": {"qdd10nb24a01g1": "share mount/environment unavailable", "qdd10nb24a10g1": "limited local disk; leave original training/wide chain on this node"}}, "estimate_GiB": 0.8301296830177307, "pilot_gate_job": "18761", "pilot_array_job": "18760", "training_job": "18235"}

pilot-submission.json：{"job_id": "18760", "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=02:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-pilot", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--array=0-5%1", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run.sh", "pilot-tasks.json"]}

pilot-gate-submission.json：{"job_id": "18761", "dependency": "afterok:18760", "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=00:15:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-pilot-gate", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--dependency=afterok:18760", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/finalize-pilot.sh"]}

pilot-status-submission.json：{"job_id": "18769", "dependency": "afterany:18760", "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=00:30:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-pilot-status", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--dependency=afterany:18760", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/report.sh"]}

full-submission.json：[{"job_id": "18851", "node": "qdd10nb24a02g1", "group": "ready-parallel", "tasks": 31, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a02g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-ready-parallel", "--array=0-30%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "ready-parallel-qdd10nb24a02g1-tasks.json"]}, {"job_id": "18852", "node": "qdd10nb24a02g1", "group": "dependent-parallel", "tasks": 40, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a02g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-dependent-parallel", "--array=0-39%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "dependent-parallel-qdd10nb24a02g1-tasks.json"]}, {"job_id": "18853", "node": "qdd10nb24a03g1", "group": "ready-parallel", "tasks": 31, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a03g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-ready-parallel", "--array=0-30%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "ready-parallel-qdd10nb24a03g1-tasks.json"]}, {"job_id": "18854", "node": "qdd10nb24a03g1", "group": "dependent-parallel", "tasks": 40, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a03g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-dependent-parallel", "--array=0-39%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "dependent-parallel-qdd10nb24a03g1-tasks.json"]}, {"job_id": "18855", "node": "qdd10nb24a04g1", "group": "ready-parallel", "tasks": 30, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a04g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-ready-parallel", "--array=0-29%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "ready-parallel-qdd10nb24a04g1-tasks.json"]}, {"job_id": "18856", "node": "qdd10nb24a04g1", "group": "dependent-parallel", "tasks": 40, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a04g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-dependent-parallel", "--array=0-39%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "dependent-parallel-qdd10nb24a04g1-tasks.json"]}, {"job_id": "18857", "node": "qdd10nb24a09g1", "group": "ready-parallel", "tasks": 30, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a09g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-ready-parallel", "--array=0-29%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "ready-parallel-qdd10nb24a09g1-tasks.json"]}, {"job_id": "18858", "node": "qdd10nb24a09g1", "group": "dependent-parallel", "tasks": 40, "concurrency": 2, "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a09g1", "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-dependent-parallel", "--array=0-39%2", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run-parallel.sh", "dependent-parallel-qdd10nb24a09g1-tasks.json"]}]

report-submission.json：{"job_id": "18859", "dependency": "afterany:18851:18852:18853:18854:18855:18856:18857:18858", "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=00:30:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-report", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--dependency=afterany:18851:18852:18853:18854:18855:18856:18857:18858", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/report.sh"]}

pilot-estimate.json：/share持久占用估算 0.001415 GiB，20 GiB门槛通过；未使用超额确认。

full-estimate.json：/share持久占用估算 0.830130 GiB，20 GiB门槛通过；未使用超额确认。

NiBr2-G96-short pilot：{"done": true, "all_fields_equal": true, "comparisons": 972, "max_linearity_abs_error": 2.7851862085908046e-14}

仅单结构pilot（不是20结构全量）：{"scope": "PILOT one structure111, NOT full20", "values": {"42": {"residual": 0.00013651185632149757, "residual_norm": 0.0004609075829376663, "response_norm": 3.3763190638331895}, "43": {"residual": 0.00012554185014639066, "residual_norm": 0.00042391100873738144, "response_norm": 3.376650959364917}, "44": {"residual": 0.00012194681142657493, "residual_norm": 0.00041172400823921056, "response_norm": 3.3762589068348974}, "ensemble": {"residual": 8.142712400766047e-05, "residual_norm": 0.0002749257661588268, "response_norm": 3.3763413544224123}}, "ratios": {"residual": 0.6368824972165221, "residual_norm": 0.6368696169025613, "response_norm": 0.9999797759963341}}

NiBr2-G96-short 的平均H物理量待补，不能先宣称J不变。

NiBr2-G96-short：待补，全量完成 0/20；训练依赖 None

NiBr2-G96-long pilot：{"done": true, "all_fields_equal": true, "comparisons": 972, "max_linearity_abs_error": 2.971928259043466e-14}

NiBr2-G96-long 的平均H物理量待补，不能先宣称J不变。

NiBr2-G96-long：待补，全量完成 0/20；训练依赖 None

CrI3-G96-short：待补，全量完成 0/20；训练依赖 18235

CrI3-G96-long：待补，全量完成 0/20；训练依赖 18235

CrI3-G128-short pilot：{"done": true, "all_fields_equal": true, "comparisons": 864, "max_linearity_abs_error": 2.575244337136975e-14}

CrI3-G128-short：待补，全量完成 0/20；训练依赖 None

CrI3-G128-long pilot：{"done": true, "all_fields_equal": true, "comparisons": 864, "max_linearity_abs_error": 2.6022877960117627e-14}

CrI3-G128-long：待补，全量完成 0/20；训练依赖 None

CrI3-G160-short pilot：{"done": true, "all_fields_equal": true, "comparisons": 864, "max_linearity_abs_error": 2.5497799977360156e-14}

CrI3-G160-short：待补，全量完成 0/20；训练依赖 None

CrI3-G160-long pilot：{"done": true, "all_fields_equal": true, "comparisons": 864, "max_linearity_abs_error": 2.1557281298677376e-14}

CrI3-G160-long：待补，全量完成 0/20；训练依赖 None

CrI3-B12-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B12-long：待补，全量完成 0/20；训练依赖 18235

CrI3-B16-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B16-long：待补，全量完成 0/20；训练依赖 18235

CrI3-B20-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B20-long：待补，全量完成 0/20；训练依赖 18235

目前没有20结构全量完成的组合，不能给出平均模型DTR比值、R/S变化或J是否改变的结论。
