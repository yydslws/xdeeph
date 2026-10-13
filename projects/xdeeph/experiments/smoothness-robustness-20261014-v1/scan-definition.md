结构编号按下划线分隔的整数元组升序；验证集取前两个、训练集取第一个不同于旧结构且有可用磁性原子的结构。每个新结构取最小的、不同于旧原子编号的磁性原子编号（从零开始）。不读预测结果做选择。平行判定为投影长度/轴长度 < 1e-8。边选择和0.20 Å壳层定义直接复用旧补充实验，远壳层按图顺序每层1条。
{
  "CrI3": [
    {
      "structure_id": "10_9",
      "target_atom_0based": 0,
      "plane_axis": "c",
      "dataset_subset": null,
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "1_7",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "validation",
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "1_9",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "validation",
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "1_3",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "train",
      "c_parallel_fallback_to_b": false
    }
  ],
  "NiBr2": [
    {
      "structure_id": "111",
      "target_atom_0based": 0,
      "plane_axis": "c",
      "dataset_subset": null,
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "4",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "validation",
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "8",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "validation",
      "c_parallel_fallback_to_b": false
    },
    {
      "structure_id": "1",
      "target_atom_0based": 1,
      "plane_axis": "a",
      "dataset_subset": "train",
      "c_parallel_fallback_to_b": false
    }
  ]
}
