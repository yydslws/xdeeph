A：CrI3 几何/磁构型诊断仍在运行，尚不能作结论。
B：主判据预先固定为全部占据带1–280；已新增1–112与113–280分段及oracle后分类诊断，尚无最终数值。
C：NiBr2 SOC方向特征评估仍在运行，尚不能判断有效。

前序v1及状态/DTR/DFT可行性任务已有交付；本次续做v2，不修改旧实验或HANDOFF。

当前pilot：NiBr2 25116；CrI3秩修正pilot 25118。原CrI3 pilot 25117不取消、不修改，其20结构覆盖17几何，固定效应设计秩至多3，不足以拟合4参数。新pilot按validation几何重复数选20结构。

后续依赖作业：原pilot生成H的核验清理 25119；通过pilot门槛后释放10模型全量计算 25120。全量尚未释放；失败时不会标记完成。补充能带核验作业见control/window-check-submission.json。

新增脚本与方法详见control/predeclared-band-windows.md、control/diagnosis_full.py、control/finish_full.py；脚本已通过语法检查，资源只申请CPU和内存。全部数值汇总完成后由Slurm最终任务更新本报告与completion.json。

最新核对：NiBr2 20结构pilot已通过，未校正及oracle能量与J同v1的最大差均为0；CrI3秩修正pilot与分窗口核验仍在运行。新增受保护源文件逐项SHA256一致。

用户追加要求“给全量充分并行”已执行：旧待执行入口25120被替换，运行中的pilot保留。全量已实际提交：1384个单结构验证、784个可与学习并行的oracle分解、252个按方案/类别/外层折拆分的学习任务、10个并行bootstrap。新任务均申请1核并绑定CPU，数组无并发上限。CV拆分等价核验通过，预测最大差0；分窗口能量复现误差1.819e-12 eV，一阶导数核验误差1.577e-10。门槛作业25124等待CrI3 pilot；最终汇总25183。记录见control/parallel-submission.json与control/parallel-plan.md。

进度核对：两材料pilot及分窗口、并行等价核验均已通过，全量已释放，244个单核任务在4节点运行。NiBr2准备被标签/原子顺序断言保护性中止；已定位为v1缓存行顺序与图edge顺序不同，新增按缓存明确Ni_atom对齐并逐结构验证原X/δ的准备脚本，六模型重投并纳入最终依赖，详情见control/ni-alignment-repair.md。目前尚未取得首批完整单结构分解耗时，预计剩余1–3小时为区间估算，不能当成完成承诺。
