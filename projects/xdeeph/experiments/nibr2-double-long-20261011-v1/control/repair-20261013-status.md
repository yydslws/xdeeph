CPU评估已实际提交并启动。清单20571成功，14周期+best，共15点。周期89到1246；下一周期1335晚于结束1322。全部params/states恢复读取通过；394个保护文件提交后hash不变。

作业依赖见repair-20261013-submission.json；取消前队列和取消日志在各实验control。无%N、无ArrayTaskThrottle，无节点槽位数量限制。空间登记按实测加50%并保守覆盖缓存上限，不足90秒等待；登记等待者预留量为0。早期空登记问题已通过本轮CPU任务内辅助step初始化，不修改其他作业。

科学统计复用原storage-slim v2 wide/mechanism和j-error v2 worker。新旧onsite gap统一用v2新敏感度：seed43/44复用已完成v2，seed42五个参考点补测。全部新数据仅在本实验和v2 double-long目录。汇总20587待各评估数组及v2归约成功后写两张曲线和results.md；尚未报告J改善结论。
