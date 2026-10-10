已完成的推理结果已汇总，其余作业状态见下表。

| model | material | train_bs | test_structures | deepx_test_mae | train_bs_inference_mae | bs1_inference_mae | bs1_over_train_bs | bs1_over_deepx | bs1_pooled | bs1_structure_mean | train_bs_pooled | train_bs_structure_mean | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch-4 | CrI3 | 4 | 196 | 8.921753e-05 | 8.9219142e-05 | 0.0076120433 | 85.3185 | 85.320041 | 0.0076120433 | 0.0076120433 | 8.9219142e-05 | 8.9219142e-05 | done |
| wide-batch-4 | CrI3 | 4 | 196 | 7.982262e-05 | 7.9870021e-05 | 0.0095630946 | 119.73322 | 119.80432 | 0.0095630946 | 0.0095630946 | 7.9870021e-05 | 7.9870021e-05 | done |
| wide-batch-4-long | CrI3 | 4 | 196 | 4.371546e-05 | 4.3709543e-05 | 0.0084771208 | 193.94211 | 193.91585 | 0.0084771208 | 0.0084771208 | 4.3709543e-05 | 4.3709543e-05 | done |
| wide-blocks-5-long | CrI3 | 1 | 196 | 4.63177e-05 | 4.6317653e-05 | 4.6317653e-05 | 1 | 0.99999899 | 4.6317653e-05 | 4.6317653e-05 | 4.6317653e-05 | 4.6317653e-05 | done |
| wide-lr-2p5e-4-long | NiBr2 | 1 | 100 | 3.217437e-05 | 3.2174248e-05 | 3.2174248e-05 | 1 | 0.99999622 | 3.2174248e-05 | 3.2174248e-05 | 3.2174248e-05 | 3.2174248e-05 | done |
| historical-batch-16-2026-09-21_08-09-05 | CrI3 | 16 | 196 | 0.0002583767 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-2-2026-09-20_12-42-07 | CrI3 | 2 | 196 | 9.576259e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-4-2026-09-20_12-42-07 | CrI3 | 4 | 196 | 9.203978e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-4-long-2026-09-21_15-11-10 | CrI3 | 4 | 196 | 5.437801e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-8-2026-09-21_08-08-37 | CrI3 | 8 | 196 | 0.0001229913 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40 | CrI3 | 4 | 196 | 5.326237e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17 | CrI3 | 4 | 196 | 4.9677e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-irreps-wide-batch-4-long-2026-09-23_14-12-23 | CrI3 | 4 | 196 | 5.147835e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-2-2026-09-20_20-55-25 | NiBr2 | 2 | 100 | 8.330697e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-2-long-2026-09-21_19-23-33 | NiBr2 | 2 | 100 | 5.98484e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-batch-4-2026-09-20_22-16-06 | NiBr2 | 4 | 100 | 8.49764e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17 | NiBr2 | 2 | 100 | 3.270132e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |
| historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17 | NiBr2 | 2 | 100 | 3.261558e-05 |  |  |  |  |  |  |  |  | skipped_incompatible |

历史失败尝试（均未用于 MAE）：[
  {
    "job_id": "17717",
    "reason": "Slurm RaisedSignal:53 before script startup; no inference result"
  },
  {
    "job_id": "17716",
    "reason": "Default sampler shuffled test indices; first index 85 instead of 0; rejected before model forward"
  },
  {
    "job_id": "17718",
    "reason": "Default sampler shuffled test indices; first index 85 instead of 0; rejected before model forward"
  },
  {
    "job_id": "17758",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17759",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17760",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17761",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17762",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17763",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17764",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17765",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17766",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17767",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17768",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17769",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17770",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17771",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17772",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17773",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17774",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17775",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17776",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17777",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17778",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17779",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17780",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17781",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17782",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  },
  {
    "job_id": "17783",
    "reason": "旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。"
  }
]


方法：原 checkpoint split 的 test 列表，顺序不变；原训练图 DFT 标签；fp32、by_structure、binding 指定 best epoch。MAE 使用所有有效复数 Hamiltonian 元素的误差模长。保留 pooled 和逐结构均值。推理配置、环境复用指定实验，target_symmetrize=true。前向入口排除 global_batch=-1 的 padding，核对每批全局结构索引及节点数。最后不足一批单独标记。校验允许相对误差 1%，主汇总选择两个校验模型均通过且总偏差更小的方式。

校验结果：

```json
[
  {
    "model": "wide-blocks-5-long",
    "log_test_mae": 4.63177e-05,
    "pooled": 4.631765340071458e-05,
    "structure_mean": 4.6317653400714574e-05,
    "structures": 196,
    "native_forward_structure_mean": 3.252540615476948e-05,
    "pooled_relative_error": 1.0060794344290969e-06,
    "structure_mean_relative_error": 1.0060794345401192e-06
  },
  {
    "model": "wide-lr-2p5e-4-long",
    "log_test_mae": 3.217437e-05,
    "pooled": 3.2174248236201594e-05,
    "structure_mean": 3.2174248236201594e-05,
    "structures": 100,
    "native_forward_structure_mean": 2.0985094906791346e-05,
    "pooled_relative_error": 3.78449674087733e-06,
    "structure_mean_relative_error": 3.78449674087733e-06
  }
]
```

失败作业：[{"job": "CrI3--historical-batch-16-2026-09-21_08-09-05--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-16-2026-09-21_08-09-05--bs16", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-2-2026-09-20_12-42-07--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-2-2026-09-20_12-42-07--bs2", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-4-2026-09-20_12-42-07--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-4-2026-09-20_12-42-07--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-4-long-2026-09-21_15-11-10--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-4-long-2026-09-21_15-11-10--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-8-2026-09-21_08-08-37--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-batch-8-2026-09-21_08-08-37--bs8", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-irreps-wide-batch-4-long-2026-09-23_14-12-23--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "CrI3--historical-irreps-wide-batch-4-long-2026-09-23_14-12-23--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-2-2026-09-20_20-55-25--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-2-2026-09-20_20-55-25--bs2", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-2-long-2026-09-21_19-23-33--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-2-long-2026-09-21_19-23-33--bs2", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-4-2026-09-20_22-16-06--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-batch-4-2026-09-20_22-16-06--bs4", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17--bs2", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17--bs1", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}, {"job": "NiBr2--historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17--bs2", "error": "skipped_incompatible: missing basis_rmax; user requested no compatibility changes"}]

控制记录：历史模型没有 control/runs 对应 JSON，不能作三方核对，注册表与 train.toml 的核对见 inventory.json；不使用其他同名正式模型的 JSON 冒充历史记录。
