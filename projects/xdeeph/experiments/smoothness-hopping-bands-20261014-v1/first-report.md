CPU 4核、16G；数组不设并发上限。

CrI3：原子0，结构10_9；S存在：False。所选模型：CrI3-G160-short-seed42, CrI3-B16-short-seed42, CrI3-G160-long-seed42, CrI3-B16-long-seed42。
touching各壳层边数：[12, 6, 8, 4, 8, 12, 4]。
other各壳层边数：[31, 1, 1, 1, 1, 1, 1, 1]。
pilot全部比较差值0；节点本地峰值1.0593 GiB，执行耗时（不含等待）6.43分钟，/share新增50.82 MiB。

NiBr2：原子0，结构111；S存在：True。所选模型：NiBr2-G160-short, NiBr2-B20-short, NiBr2-G160-long, NiBr2-B16-long。
touching各壳层边数：[12, 12, 12, 24]。
other各壳层边数：[31, 1, 1, 1]。
pilot全部比较差值0；节点本地峰值1.0312 GiB，执行耗时（不含等待）7.95分钟，/share新增54.03 MiB。

所存块未压缩预计4.7205 GiB，新增总占用上界6.1134 GiB，每任务节点本地登记1.5890 GiB。

原数组21939；因节点01在代码启动前signal53退出，补交数组22036（52–81，排除该节点）；新分析22037。原分析22035因原数组失败依赖无法运行，遵照要求未修改或取消。

PNG、PDF、CSV与说明全部保存在本实验目录；不写results/summaries；不更新HANDOFF；不生成PPT。
