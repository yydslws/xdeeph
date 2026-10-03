# xDeepH 当前工作

## 当前主实验

当前研究重心是 **Basis Size Comparison**。

研究 radial basis 的 `basis_type` 和 `basis_num` 对：

- Hamiltonian validation MAE
- fixed-|m| magnetic directional smoothness

的影响。

当前比较两个材料：

- CrI3
- NiBr2

basis 网格：

- Gaussian 96 / 128 / 160
- Bessel 12 / 16 / 20

Gaussian 配置中的 `basis_num = 0` 表示默认 Gaussian 128。

每个配置比较 short / long 两个训练 budget，共 24 个目标位置。

当前只改变：

- `basis_type`
- `basis_num`
- short / long training budget

同一 short/long 配对保持 material、dataset/split、backbone、optimizer、batch、blocks 和 seed 一致。

## 正式测评

Hamiltonian accuracy 使用 validation MAE。

Directional smoothness 使用：

**Directional Taylor Residual，`se-taylor-v1`**

正式定义见：

`methods/directional_smoothness/CURRENT.md`

当前 DTR：

- fixed-|m|
- 4 个 validation structures
- 每个 structure 2 个 tangent directions
- cubic Taylor fit
- 最终取 8 个 residual 的算术平均

训练完成且 checkpoint 可用的当前实验模型都测 DTR。

MAE gate：

`MAE <= 1.20 * best comparable MAE`

只用于后续 accuracy-smoothness 正式比较，不决定是否计算 DTR。

smoothness inference 使用 streaming：

每个 structure infer → 立即统计 → 保存小结果 → 删除本次可重复的 Hamiltonian 中间文件 → 下一个 structure。

## 当前进度

### 已经完整得到训练 + DTR

CrI3 short：

- G96
- G160
- B12
- B16
- B20

CrI3 long：

- G160
- B16

NiBr2 short：

- G96
- G160

NiBr2 long：

- G96
- G160

### 已经在补的任务

G128 short：

- CrI3：training `15291`
- NiBr2：training `15293`

对应 short DTR 已挂 dependency：

- CrI3：`15393` after `15291`
- NiBr2：`15399` after `15293`

对应 G128 long 已挂 dependency：

- CrI3：training `15395` after `15291`
- NiBr2：training `15401` after `15293`

对应 long DTR：

- CrI3：`15397` after `15395`
- NiBr2：`15403` after `15401`

其他 long training：

- CrI3 G96：`15382`
- CrI3 B12：`15326`
- CrI3 B20：`15327`
- NiBr2 B12：`15328`
- NiBr2 B16：`15329`
- NiBr2 B20：`15330`

对应 long DTR 已挂 dependency：

- CrI3 G96：`15405`
- CrI3 B12：`15332`
- CrI3 B20：`15407`
- NiBr2 B12：`15409`
- NiBr2 B16：`15411`
- NiBr2 B20：`15413`

NiBr2 short Bessel DTR：

- B12：`15385`
- B16：`15387`
- B20：`15389`

目前 dependency submission 没有记录 blocker。

实时 Slurm 状态见：

`control/jobs/current.md`

完整 dependency 记录见：

`control/evaluations/basis-dependencies-20261003/submissions.json`

## 当前科学认识

现有结果还不能说明 basis_num 与 MAE 或 DTR 存在普遍单调关系。

已经看到：

- CrI3 short：G160 相比 G96，MAE 略差但 DTR 更低
- NiBr2 short：G160 相比 G96，MAE 更差但 DTR 更低
- NiBr2 long：G160 相比 G96，MAE 更好但 DTR 更高

因此目前重点不是宣布“basis 越大越好/越差”，而是等 24 个位置补齐后检查：

- 同一 family 内 basis_num 趋势
- short → long 后趋势是否保持或反转
- MAE 与 DTR 是否解耦
- training budget 是否与 basis capacity 存在交互

Gaussian 和 Bessel 分别看自己的 basis 数量尺度，不直接把相同数字视为相同容量。

## 下一步

先等待已经挂好的训练和 DTR dependency 自动完成。

24 个位置补齐后：

1. 更新 MAE + DTR 汇总表
2. 分 CrI3 / NiBr2 分析
3. 分 Gaussian / Bessel 看 basis_num 趋势
4. 比较 short → long 的 ΔMAE 和 ΔDTR
5. 再判断是否存在稳定的 basis capacity 规律

当前实验定义：

`experiments/basis-size-comparison-20260929/`

结果：

`results/summaries/basis-size-comparison/`
