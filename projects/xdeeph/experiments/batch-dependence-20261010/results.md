# Batch dependence, 2026-10-10

A = CrI3 capacity-scan-gaussian-n160-long, best epoch 338, training/validation bs=1; B = historical CrI3 batch-4, best epoch 293, training/validation bs=4.

T1/T2/T4 and captured T5 forwards use N3/fp64 on GPU; statistics use CPU. Distinct structure_id values are used for all replicas. No training steps are executed. Original checkpoints, results and HANDOFF are read-only. Hash checks and runtime evidence are retained in acceptance.json.

MAE is mean absolute complex error over valid spinful matrix entries in native H units, with no unit conversion. Relative differences use the Frobenius norm over the same valid entries; H(1) is the denominator. T3 uses all valid directed blocks, including Hermitian partners, and compares delta power with single-structure H power. Modified magnetic inputs retain DFT labels only as provenance; no DFT accuracy claim is made for those hypothetical magnetic states.

## T1: copy count

| Model | n | DFT MAE | relative H(n)-H(1) | max replica relative difference |
|---|---|---|---|---|
| A | 1 | 4.942595534e-05 | 0.000000000e+00 | 0.000e+00 |
| A | 2 | 6.416060012e-03 | 2.645359137e-02 | 3.235e-16 |
| A | 3 | 9.062476730e-03 | 3.897855102e-02 | 2.636e-16 |
| A | 4 | 1.062280348e-02 | 4.666889965e-02 | 2.885e-16 |
| A | 5 | 1.168470450e-02 | 5.198801435e-02 | 3.377e-16 |
| A | 6 | 1.246827075e-02 | 5.594841653e-02 | 2.855e-16 |
| A | 8 | 1.356926713e-02 | 6.155671184e-02 | 2.796e-16 |
| B | 1 | 7.971114654e-03 | 0.000000000e+00 | 0.000e+00 |
| B | 2 | 3.430778578e-03 | 1.559988767e-02 | 2.899e-16 |
| B | 3 | 1.313610171e-03 | 2.275872746e-02 | 3.006e-16 |
| B | 4 | 9.944345090e-05 | 2.709169975e-02 | 3.029e-16 |
| B | 5 | 9.346256117e-04 | 3.007093544e-02 | 2.953e-16 |
| B | 6 | 1.596623097e-03 | 3.227900617e-02 | 3.062e-16 |
| B | 8 | 2.534443982e-03 | 3.538773990e-02 | 3.040e-16 |

![MAE vs n](/share/lws/projects/xdeeph/experiments/batch-dependence-20261010/T1-mae.png)

## T2: companion and order

| Model | combination | 84_4 position (0-based) | relative to single | relative to [84_4,84_4] | relative to [84_4,32_6] |
|---|---|---|---|---|---|
| A | n2 | 0 | 2.645359137e-02 | 0.000000000e+00 | 2.703837442e-05 |
| A | pair-32 | 0 | 2.643568680e-02 | 2.703871939e-05 | 0.000000000e+00 |
| A | pair-20 | 0 | 2.641918243e-02 | 7.476439038e-05 | 4.937784494e-05 |
| A | reverse-32 | 1 | 2.643568680e-02 | 2.703871939e-05 | 2.803961515e-16 |
| B | n2 | 0 | 1.559988767e-02 | 0.000000000e+00 | 8.970807224e-05 |
| B | pair-32 | 0 | 1.554223721e-02 | 8.970948721e-05 | 0.000000000e+00 |
| B | pair-20 | 0 | 1.555004242e-02 | 1.223188664e-04 | 5.020372770e-05 |
| B | reverse-32 | 1 | 1.554223721e-02 | 8.970948721e-05 | 2.932199177e-16 |

Actual sampler order and any controlled reversal are recorded in T2-order-audit.json.

## T3: delta distribution

| Partition | Part | delta power share | H(1) power share |
|---|---|---|---|
| geometry | hopping | 100.000000% | 50.014814% |
| element_pair | Cr-I | 21.905230% | 34.047355% |
| spin_group | diagonal | 96.920579% | 99.929952% |
| spin_group | offdiagonal | 3.079421% | 0.070048% |
| spin_block | down-down | 48.626954% | 49.989718% |
| spin_block | down-up | 1.539710% | 0.035024% |
| spin_block | up-down | 1.539710% | 0.035024% |
| spin_block | up-up | 48.293625% | 49.940234% |
| angular_momentum | 0-0 | 3.063591% | 30.743939% |
| angular_momentum | 0-1 | 3.912589% | 6.287573% |
| angular_momentum | 0-2 | 6.948071% | 8.978866% |
| angular_momentum | 1-0 | 3.912589% | 6.287573% |
| angular_momentum | 1-1 | 7.573359% | 21.151324% |
| angular_momentum | 1-2 | 31.039396% | 4.464014% |
| angular_momentum | 2-0 | 6.948071% | 8.978866% |
| angular_momentum | 2-1 | 31.039396% | 4.464014% |
| angular_momentum | 2-2 | 5.562940% | 8.643832% |
| element_pair | I-I | 77.743234% | 28.143612% |
| element_pair | Cr-Cr | 0.351536% | 37.809033% |
| geometry | onsite | 0.000000% | 49.985186% |

Each partition family independently sums to 100%; different families overlap and must not be added together. Orbital labels l_i-l_j include all radial shells and spin blocks.

## T4: magnetic inputs

| Input | relative bs2-bs1 | absolute delta norm | H(1) norm |
|---|---|---|---|
| original | 2.645359137e-02 | 2.242553561e+01 | 8.477312320e+02 |
| zero | 3.123693453e-02 | 2.248575095e+01 | 7.198449941e+02 |
| parallel-z | 2.653709747e-02 | 2.250092610e+01 | 8.479045652e+02 |

Zero mode sets magnitude and angles to zero while retaining the atomic magnetic flags. Parallel-z mode retains each magnitude and flag and sets theta=phi=0. All other physical input fields are unchanged.

## T5: module capture

Flax NNX capture with public __call__ sow wrappers; Linen capture_intermediates=True unsupported; automatic method_outputs has staticmethod incompatibility

First relative difference >1e-10: `nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm` (TRLayerNorm; 2.929176271e-01).

Full forward completion order, including all submodules, is in T5-forward-order.csv; all tensor leaves and alignment decisions are in T5-leaves.csv. There are 760 call completions and 2371 tensor leaves, with no unmatched tensors. Node, hopping and full-edge tensors are aligned using the actual global structure assignments and edge sorting. After Hermitian symmetrization and masking valid entries, captured final predictions agree with the standard saved predictions to <3e-16 relative. Only installed public Python interfaces were used; no encrypted source was decrypted or decompiled.

At the first differing norm, the fitted scalar is 0.70708237337716, compared with 1/sqrt(2) = 0.70710678118655; relative residual after fitting is 1.653251309e-05. This supports a batch-wide normalization problem, but does not establish the exact reduction formula without inspecting source.

| Completion sequence | Module | relative difference | absolute delta norm |
|---|---|---|---|
| 533 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | 2.929176271e-01 | 2.229917261e+00 |
| 536 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update | 3.068857990e-02 | 2.229917261e+00 |
| 639 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | 5.841145019e-01 | 2.971892325e+00 |
| 641 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update | 4.286561951e-02 | 3.143357631e+00 |
| 744 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | 3.743873895e-01 | 2.667356629e+00 |
| 747 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update | 4.093342877e-02 | 7.055469803e+00 |
| 754 | nn_main_net/nn_mag_tail/lin_edge | 3.794804133e-02 | 2.291055917e+01 |
| 756 | nn_main_net | 2.688198961e-02 | 2.291055917e+01 |
| 758 | nn_decouple_H | 2.688198961e-02 | 2.291055917e+01 |
| 759 | (root model) | 2.689598360e-02 | 2.280056533e+01 |

Absolute differences grow through later edge updates and projection, while relative differences are not monotonic because feature widths and reference norms change. The onsite magnetic branch remains at roundoff; the final symmetrized valid Hamiltonian differs by 2.64536%.

## T6: continued initialization

Continued initialization from B best epoch 293 with max_epoch=0, new_training_data=false, new_optimizer=false. The training-loop method is intercepted after model/state restoration; one train/validation/test batch is read, and zero update steps are allowed. Effective values are checked against the saved initialized configuration, dataloader logs and actual batch contents/dtypes. edge_budget is inert under the final by_structure sampler; its effective configuration value is still verified.

| Setting | Source value | Requested value | Effective value | Classification |
|---|---|---|---|---|
| batch_size | 4 | 1 | 4 | overridden_by_source |
| float_type | fp32 | fp64 | fp64 | effective |
| sampler_type | by_structure | by_edge | by_structure | overridden_by_source |
| edge_budget | 8192 | 4096 | 8192 | overridden_by_source |

T6 performs initialization and batch inspection only, with no model forward or optimizer update. The float_type test requests fp64; the other isolated configuration tests retain B's fp32 source setting. This does not introduce any fp32 inference.

The original serialized source lacks vr_focus_size. Both source and requested runtime config receive only an in-memory default vr_focus_size=256, matching the existing project compatibility adapter. Input request files normalize legacy disk_shards_indices/common_orbital_types/bs3b_orbital_types types for the installed parser. None of the four tested source settings is changed by these compatibility repairs; original files remain unchanged.

## T1-T6 summary

| Task | Result |
|---|---|
| T1 | A 最优 n=1，B 最优 n=4；n=8 相对单份输出差异分别为 6.156% 和 3.539%，同 batch 副本一致。 |
| T2 | 更换同伴改变 84_4 输出：A 2.70e-5–7.48e-5，B 8.97e-5–1.22e-4；反转顺序仅约 3e-16。 |
| T3 | 差异几乎全部在 hopping；I–I 占 77.743%，自旋非对角占 3.079%，p–d/d–p 占 62.079%。 |
| T4 | bs2 相对 bs1：original 2.64536%；zero 3.12369%；parallel-z 2.65371%。 |
| T5 | 首差异：磁性尾部第 0 个 edge update 的 TRLayerNorm，29.292%；缩放 0.707082≈1/√2，最终 H 差异 2.645%。 |
| T6 | 源模型覆盖 batch_size（4）、sampler_type（by_structure）、edge_budget（8192）；float_type=fp64 生效；零训练更新。 |

问题最可能出在磁性尾部 edge update 的 TRLayerNorm：归一化错误地包含 batch/边维度，主导表现为按数量缩放，并伴随较弱的跨结构统计量泄漏；具体 reduction 公式未经源码验证。

