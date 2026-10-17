四结构非共线冻结交换场响应的 DFT CrI3 J1 按旧无序键约定为约2.646 meV，与旧价带5.38和全部占据24.6 meV均不满足30%接近标准；参考态和方法不同，这不是对旧窗口物理正确性的独立证明。
模型/DFT和onsite oracle的全量结果仍在计算，尚无最终四结构区间。

状态：running_noncollinear。用户已授权使用现有非共线参考态；最初共线方案的失败记录保留于control/collinear-incomplete-report.md，不再构成本路线阻塞。

已完成CPU/fp64非共线/SOC/非正交小体系有限差分、共线极限和周期像独立核对。两材料pilot通过；38个正式任务均已完成DFT的8→12 k网格及256→512围道检查，正在计算model/oracle。最终汇总作业27660会在各任务结束后检查完整性、bootstrap及SHA256，全部通过才标complete。

方法是完整spinor Green函数的2×2切向响应，再投影至各向同性Heisenberg系数；不任意补全不可识别的3×3交换张量。只旋转onsite时间反演奇纵向交换场，SOC和hopping保留在冻结参考H中。所有设置见control/predeclared.md非共线修订，CrI3壳层几何修正见control/predeclared-shell-clarification.md。

无训练、无DFT、无GPU，不修改旧结果或HANDOFF。onsite旧线汇总见closeout.md，最终新定义结论待oracle完成。
