# /share/lws 工作区规则

本文件适用于 `/share/lws` 下所有项目。

## 数据保护

模型权重、checkpoint、训练状态、配置、dataset split、训练日志和科研原始数据都视为持久数据。

无论这些文件位于：

- runs
- checkpoints
- results
- experiments
- outputs
- jobs
- tmp

都不能仅根据目录名判断可以删除。

未经用户明确授权：

- 不删除 checkpoint
- 不删除训练状态
- 不删除 dataset / split
- 不删除训练记录
- 不做大范围递归清理
- 不使用 `git clean` 或宽泛 `find ... -delete`

如果只是清理可重复生成的 inference/cache，只删除当前任务明确产生并确认可重新生成的文件。

## 模型操作

检查、盘点、hash 校验默认都是只读操作。

除非用户明确要求，不要：

- 移动模型
- 重命名模型
- 覆盖模型
- 去重模型
- 重新训练模型

模型迁移必须先独立复制并验证完整性，再更新引用。不要直接修改保存好的模型权重或配置。

## 项目规则

进入具体项目后，优先遵守该项目自己的 `AGENTS.md`。
