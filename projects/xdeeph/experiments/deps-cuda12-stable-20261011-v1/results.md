bs 依赖还没测完，暂时不能下结论。
已有 bs=1 结果换环境会不会变，还没完成验证。
旧环境训练的 bs=4 模型能否正常用，196 个 test 结构复测还没完成。
新环境不带历史 XLA_FLAGS 的单结构 fp64 推理成功，未重现算法索引越界；本次没有验证训练场景。

Python 3.12.12；deepx-pack 1.3.2 来自原来的同一只 wheel，SHA256 e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1。无依赖冲突，不改旧环境，不训练。

两个环境变化的包（完整逐包对照见 env-diff.csv）：

| package | old_version | new_version |
| --- | --- | --- |
| absl-py | 2.5.0 | 2.5.1 |
| dataclasses-json |  | 0.6.7 |
| flax | 0.12.7 | 0.12.6 |
| fonttools | 4.65.0 | 4.66.1 |
| jax | 0.11.0 | 0.9.2 |
| jax-cuda12-pjrt | 0.11.0 | 0.9.2 |
| jax-cuda12-plugin | 0.11.0 | 0.9.2 |
| jaxlib | 0.11.0 | 0.9.2 |
| jaxtyping |  | 0.3.11 |
| marshmallow |  | 3.26.2 |
| msgpack | 1.2.2 | 1.2.3 |
| mypy-extensions |  | 1.1.0 |
| numpy | 2.5.3 | 2.5.4 |
| nvidia-cudnn-cu12 | 9.26.0.51 | 9.27.0.42 |
| nvidia-nccl-cu12 | 2.31.2 | 2.32.3 |
| nvidia-nvshmem-cu12 | 3.7.2 | 3.8.0 |
| orbax-checkpoint | 0.12.1 | 0.12.0 |
| orbax-export |  | 0.0.8 |
| pip | 25.0.1 |  |
| pyparsing | 3.3.2 | 3.3.3 |
| simplejson | 4.1.2 | 4.2.0 |
| typing-inspect |  | 0.9.0 |
| uvloop | 0.22.1 | 0.23.0 |
| wadler-lindig |  | 0.1.7 |
| zipp | 4.1.0 | 4.1.1 |

缓存单独限额 8 GiB。额外的 filelock 4.1.0 只装在本实验 cache-helper 目录，为新进程提供缓存锁；三个环境的安装目录都未因此改动。首次冒烟进程启动时没有这个辅助包，因此该进程跳过持久缓存，数值计算照常完成。

判读标准在推理前写入 protocol.json：两模型 T1 的 n≥2 和 T2 伴随影响都 ≤1e-10 才支持依赖原因；仍是 1e-2 量级则不支持；中间数值如实报告。推理是否 bs 无关与旧 bs=4 模型能否使用分开判断。

参数树逐叶按 dtype、shape 和字节 SHA256 对照：

| model | old_success | new_success | leaf_count | all_leaf_hashes_identical |
| --- | --- | --- | --- | --- |
| CrI3-G160-long-seed42 | True | True | 955 | True |
| CrI3-G96-short-seed42 | True | True | 955 | True |
| NiBr2-G96-long | True | True | 729 | True |
| NiBr2-B20-long | True | True | 729 | True |
| batch-4 | True | True | 729 | True |
| wide-batch-4 | True | True | 729 | True |
| wide-batch-4-long | True | True | 729 | True |

xlafix 修的是 cuBLASLt plan 缓存中的算法列表被缩短，引发 `Algorithm index is out of range: 2 >= 1`。补丁统一请求完整算法列表并修正缓存失效条件。历史 flags 为 `--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false`；T1/T2 等对照保留这些设置，另做不带 flags 的冒烟。无训练测试，不能保证所有训练场景。

带历史 flags 的 GPU fp64 冒烟：True，设备 ['cuda:0']。

保护清单 432 个文件；结束 hash 核验：待完成。HANDOFF 未更新；原始 Hamiltonian 不保存在 /share。
