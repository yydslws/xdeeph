新环境的 bs 依赖还没测完，现在不能下结论。
已有 bs=1 结果换环境会不会变，还要看逐元素、MAE 和 wide DTR 实测。
旧环境训练的 bs=4 模型能不能正常用，还要看同一套 196 个 test 结构的复测。
xlafix 修过 cuBLASLt 算法缓存索引越界；新环境是否重现，等待 GPU 冒烟。

依赖解析已通过，正在安装。deepx-pack 1.3.2 复用原环境同一只本地 wheel，SHA256 为 e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1。Python 为 3.12.12。

判读标准已在推理前写入 protocol.json：T1 的 n≥2 和 T2 的伴随影响都 ≤1e-10 才支持依赖原因；仍为 1e-2 量级则不支持；中间值如实报告。推理是否 bs 无关、旧环境训练的 bs=4 模型能否正常使用，分开判断。

bs=4 test 复测保留旧实验 fp32，保证与旧 test MAE 同口径；T1/T2/超胞和 bs=1 对照为 N3 fp64。NiBr2 B20-long 使用旧正式评价记录的 tmp/runtime-models checkpoint，它属于持久数据，只读保护。

xlafix 补丁让共享 cuBLASLt plan 始终请求完整算法列表，并避免请求数量变化把缓存算法列表缩成一个，从而修复 `Algorithm index is out of range: 2 >= 1`。历史还禁用了 command buffer 和 cuBLASLt。新环境会分别带这些 flags 和不带 flags 做推理；本次不训练，因此推理通过也不能保证所有训练场景都不再触发旧错误。
