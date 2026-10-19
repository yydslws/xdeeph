新实验在 fp64 图送入模型前调用；为每个模型、构型、状态使用独立输出目录：

```python
from common.moment_clip import prepare_moments
magmom, changes = prepare_moments(
    record['magmom'], record['x'], material,
    output_dir / model_id / structure_id / state_id,
    split=model_dataset_split,
)
# 将返回的 magmom 写入此次推理图，再执行 CPU/fp64/bs=1 推理。
```

入口会比较模型 split 与审计 CSV 指定 split 的文件 SHA256；相同则使用 CSV 范围，否则只读取该模型训练 ID 对应图的 x/magmom 重算同元素范围并记录图 SHA256。可通过 `graph=` 提供模型实际训练图（若与项目参考图不同，必须提供）。输出 `clipped-moments.json` 是实际改变列表，未改变为 `[]`；`moment-clip-provenance.json` 保存 CSV SHA256、两份 split SHA256、实际范围和诊断越界列表。原子序号从 0 开始，记录字段 `original/new` 的单位是 μB。

原样推理的诊断调用 `check_moments_in_range` 只报告不修改；或在上述入口设置 `enabled=False, raw_reason='具体诊断原因'`，此时实际截断记录为 `[]`，越界报告仍会保存。单独使用基础接口时，先 `bounds=load_training_range(material, model_dataset_split, graph=...)`，再向 `clip_magnetic_moments` / `check_moments_in_range` 传入 `training_range=bounds`。省略该参数明确表示使用审计 CSV 指定的参考训练 split，不表示自动识别当前模型。

验证：

```bash
PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 /share/lws/environments/deeph/bin/python -B -m unittest discover -s code/tests/current -p test_moment_clip.py -v
sbatch experiments/moment-clip-code-20261019-v1/control/integration.sbatch
```

慢测试以 `MomentClipSlowTests` 类、`slow=True` 和 `RUN_MOMENT_CLIP_SLOW=1` 标识/启用；默认 unittest 会跳过。慢测试固定输出目录，复跑前应给 `integration.py` 选择新的实验输出目录，保留已存在记录（`LocalTask` 拒绝覆盖已有 run）。底层运行时使用已有受保护 DeepH 环境；推理与 JAX 新编译缓存位于计算节点 `/tmp`，只链接读取所选模型 epoch，不复制/删除 checkpoint。测试结束校验结果及源文件 hash 后删除本任务中间 H 和其它可再生 scratch。
