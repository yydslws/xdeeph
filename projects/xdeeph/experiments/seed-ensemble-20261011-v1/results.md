判读标准已在 control/predeclared.json 固定：long 的平均预测DTR/单seed几何平均更低且接近0.577、short接近1，支持long新增毛刺是seed随机噪声。同时看R和S，物理量必须从平均H重新算。

推理复用 storage-slim-20261011/v2，stats-only，N3 fp64、bs1、float64磁矩、complex128输出、CPU。每节点至多一个本实验推理任务；本地空间不足拒绝启动，不向/share回退。原始输出只在本地，成功统计校验后删除；失败留本地，不复制到/share。

本报告只把20结构全完成的组合计为完成；pilot不是全量结果。

pilot-submission.json：{"job_id": "18760", "dependency": null, "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=02:00:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-pilot", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--array=0-5%1", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/run.sh", "pilot-tasks.json"]}

pilot-gate-submission.json：{"job_id": "18761", "dependency": "afterok:18760", "command": ["sbatch", "--parsable", "--partition=gpu", "--nodelist=qdd10nb24a10g1", "--nodes=1", "--cpus-per-task=4", "--mem=32G", "--time=00:15:00", "--chdir=/share/lws/projects/xdeeph", "--job-name=ensemble-pilot-gate", "--output=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.out", "--error=/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/%x-%A_%a.err", "--dependency=afterok:18760", "/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/control/finalize-pilot.sh"]}

NiBr2-G96-short：待补，全量完成 0/20；训练依赖 None

NiBr2-G96-long：待补，全量完成 0/20；训练依赖 None

CrI3-G96-short：待补，全量完成 0/20；训练依赖 18235

CrI3-G96-long：待补，全量完成 0/20；训练依赖 18235

CrI3-G128-short：待补，全量完成 0/20；训练依赖 None

CrI3-G128-long：待补，全量完成 0/20；训练依赖 None

CrI3-G160-short：待补，全量完成 0/20；训练依赖 None

CrI3-G160-long：待补，全量完成 0/20；训练依赖 None

CrI3-B12-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B12-long：待补，全量完成 0/20；训练依赖 18235

CrI3-B16-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B16-long：待补，全量完成 0/20；训练依赖 18235

CrI3-B20-short：待补，全量完成 0/20；训练依赖 18235

CrI3-B20-long：待补，全量完成 0/20；训练依赖 18235

目前没有20结构全量完成的组合，不能给出平均模型DTR比值、R/S变化或J是否改变的结论。
