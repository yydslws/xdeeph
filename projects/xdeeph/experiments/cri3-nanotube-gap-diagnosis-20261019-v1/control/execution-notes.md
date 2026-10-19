# 执行说明（预注册不改）

- A 同时提供原报告 DFT 能窗 supplementary 口径，避免将新 edge20 口径与旧 4.2–7.3 meV 数值直接混用。主诊断仍为预注册 edge20。
- B 的截断是原 OpenMX 实空间边支持（Cr/I轨道半径之和），不是把径向基函数 rmax 错当边选择半径；与旧流程一致。无 onsite 自边共7936条，有自边8192条。
- C 直接调用旧 bands_workflow.controller 和 solve，gate.infer 保持原样；仅重定向新实验输出和在 geometry.record 返回后调用 moment_clip。calibration 和 gates 只读引用旧实验。
- 沿用现有 gpu 分区提交 CPU 作业，不申请 GPU。选择当前空闲的 a01 节点；旧实验的排除参数不是项目 AGENTS 规定，本次并未照搬该单次排除。先检查该节点 /tmp 可用空间 ≥4GiB。资源32CPU/64GiB，4个求解进程各8线程；pilot仍严格只有一个变体两个k点，验证通过后才扩展。预计单个求解约100秒量级，使用旧 pilot 数据设置2小时上限。
- 重叠程序源码 openmx.c:662–692 只 Set_OLP_Kin、output_O_nm、MPI_Finalize/exit；没有DFT自洽；保留该代码和可执行文件hash。
