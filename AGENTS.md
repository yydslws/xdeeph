# /share/lws 工作区规则

适用于 `/share/lws` 下所有项目。进入具体项目后，一并遵守该项目自己的 `AGENTS.md`。

## 数据保护

模型、checkpoint、params/states、训练配置、dataset split、训练日志和科研原始数据均为持久数据，不能仅凭目录名或扩展名判断可删除。

未经用户明确授权，禁止：
- 删除 checkpoint、训练状态或科研原始数据
- 大范围递归清理
- 移动、覆盖、去重或重训已有模型

检查、盘点与 hash 校验默认只读；清理可重算缓存时只删当前任务确认可重建的文件。

## GitHub 账号约定

`AutoWannier-lws` 与 `xDeepH` 共用同一 GitHub 账号（`yydslws`）。需认证或推送时优先复用 `xDeepH` 现有认证入口：`GH_CONFIG_DIR=/share/lws/projects/xdeeph/control/github-sync/auth`，CLI：`/share/lws/software/github-cli/gh_2.102.0_linux_amd64/bin/gh`。不读取或输出 token。
