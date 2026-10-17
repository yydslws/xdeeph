"""Bootstrap models independently, then assemble the unchanged scientific report."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import sys
from pathlib import Path
import finish_full as final

E, C, V = final.E, final.C, final.V
load, save = final.load, final.save


def model(index):
    m = load(V/'control/models.json')[index]
    entries, decomposition, learning = final.base.aggregate(m)
    bands, categories = final.windows(m) if m['material'] == 'CrI3' else ([], [])
    save(E/'models'/m['id']/'aggregate-result.json', dict(
        done=True, entries=entries, decomposition=decomposition,
        learning=learning, bands=bands, band_categories=categories))
    print('PARALLEL_AGGREGATED', m['id'], flush=True)


def assemble():
    def result(m):
        r = load(E/'models'/m['id']/'aggregate-result.json')
        assert r['done']
        return r
    def aggregate(m):
        r = result(m)
        return r['entries'], r['decomposition'], r['learning']
    def windows(m):
        r = result(m)
        return r['bands'], r['band_categories']
    final.base.aggregate = aggregate
    final.windows = windows
    try:
        final.main()
    finally:
        inventory = load(C/'sha256-parallel-before.json')
        changed = [p for p, h in inventory.items() if not Path(p).is_file() or final.base.sha(p) != h]
        save(C/'sha256-parallel-after.json', dict(all_unchanged=not changed,
             protected_files=len(inventory), changed=changed))
        complete = load(E/'completion.json')
        check = E/'parallel-check/completion.json'
        check_ok = check.is_file() and load(check).get('done', False)
        complete.update(parallel_source_hashes_unchanged=not changed,
                        parallel_equivalence_check_passed=check_ok,
                        scheduling='one structure per evaluation task; CV split by variant/category/outer fold; bootstrap by model')
        complete['done'] = bool(complete['done'] and not changed and check_ok)
        complete['status'] = 'complete' if complete['done'] else 'incomplete'
        save(E/'completion.json', complete)
        with (E/'report.md').open('a') as f:
            f.write('\n并行执行：每结构一个验证任务；学习按方案/原子类别/外层折独立，模型bootstrap独立并行；参数网格、五折划分、seed、窗口、拟合与bootstrap次数不变。')
            f.write(f'新增代码SHA256一致={not changed}；并行等价核验通过={check_ok}。详见control/parallel-plan.md。\n')
        if not complete['done']:
            raise SystemExit(1)


if __name__ == '__main__':
    assert os.environ.get('SLURM_JOB_ID'), 'CPU Slurm only'
    if sys.argv[1] == 'model':
        model(int(sys.argv[2]))
    elif sys.argv[1] == 'assemble':
        assemble()
    else:
        raise ValueError(sys.argv[1])
