# Supply Chain BERT

<p align="center">
  <img src="https://img.shields.io/badge/PaddlePaddle-2.5%2B-blue" />
  <img src="https://img.shields.io/badge/BERT-bert--base--chinese-orange" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Language-中文-red" />
</p>

> 基于 `bert-base-chinese` 的中文**产业链上下游关系分类**模型，给定两个行业或产品实体，自动判断它们之间的供应链关系。

---

## 任务定义

给定实体对 `(entity1, entity2)`，预测其关系类型：

| 标签 | 定义 | 示例 |
|:----:|------|------|
| **上游** | entity1 为 entity2 提供原材料或服务 | 钢铁冶炼 → 汽车制造 |
| **下游** | entity1 使用 entity2 的产品或服务 | 汽车制造 → 钢铁工业 |
| **其他** | 竞争、互补、监管等非直接上下游关系 | 传统能源 → 新能源 |

---

## 资源

| | 链接 |
|--|------|
| 代码 | [github.com/wuhongfei121364/supply-chain-bert](https://github.com/wuhongfei121364/supply-chain-bert) |
| 数据集 | [huggingface.co/datasets/flipped121364/supply-chain-triplets](https://huggingface.co/datasets/flipped121364/supply-chain-triplets) |
| 模型权重 | [huggingface.co/flipped121364/supply-chain-bert](https://huggingface.co/flipped121364/supply-chain-bert) |

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 下载模型权重

```python
from huggingface_hub import hf_hub_download
model_path = hf_hub_download("flipped121364/supply-chain-bert", "best_model.pdparams")
```

### 推理

```bash
# 单对预测
python infer.py --model best_model.pdparams \
    --entity1 钢铁冶炼 --entity2 汽车制造

# 批量预测
python infer.py --model best_model.pdparams \
    --pairs "钢铁冶炼,汽车制造" "半导体材料制造,集成电路制造" "传统能源,新能源"
```

输出：

```
钢铁冶炼  →  汽车制造
 关系      置信度
--------------------
 上游      0.9821 ✓
 其他      0.0124
 下游      0.0055
```

---

## 训练

### 数据格式

每行一条三元组，逗号分隔：

```
钢铁冶炼,上游,汽车制造
汽车制造,下游,钢铁工业
传统能源,其他,新能源
```

### 使用示例数据（快速验证）

```bash
python train.py --data_path data/sample_train.txt --epochs 5
```

### 使用完整数据集

从 HuggingFace 下载训练数据后：

```bash
python train.py \
    --data_path data/train.txt \
    --save_dir checkpoints \
    --epochs 20 \
    --batch_size 32 \
    --lr 3e-5
```

全部训练参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_path` | `data/sample_train.txt` | 训练数据路径 |
| `--save_dir` | `checkpoints` | 模型保存目录 |
| `--epochs` | `20` | 训练轮数 |
| `--batch_size` | `32` | 批大小 |
| `--lr` | `3e-5` | 学习率 |
| `--weight_decay` | `0.01` | 权重衰减 |
| `--warmup_proportion` | `0.1` | 学习率预热比例 |
| `--max_seq_len` | `128` | 最大序列长度 |

---

## 评估

```bash
python evaluate.py \
    --model checkpoints/best_model.pdparams \
    --data data/industry_test.json \
    --sample 1000 \
    --method stratified
```

输出包含：准确率、精确率、召回率、F1、混淆矩阵、置信度分析、错误样本分析。

---

## 数据集

完整数据集（~51 万条三元组）发布在 HuggingFace，覆盖能源、化工、电子、建材、纺织、医药、食品、机械、交通、环保等行业产业链。

```
flipped121364/supply-chain-triplets
├── train.txt                  # 训练集，~513,000 条
└── test/
    ├── industry_test.json     # 工业领域测试集
    ├── industry_test_small.json
    ├── tech_test.json         # 科技领域测试集
    └── tech_test_small.json
```

---

## 模型结构

```
bert-base-chinese
    └── [CLS] 向量 (768-dim)
        └── Dropout(0.1)
            └── Linear(768 → 3)
                └── 上游 / 下游 / 其他
```

输入格式：`[CLS] entity1 [SEP] entity2 [SEP]`

---

## 文件结构

```
supply-chain-bert/
├── train.py          # 训练
├── infer.py          # 推理
├── evaluate.py       # 评估
├── requirements.txt
└── data/
    └── sample_train.txt   # 100 条示例数据
```

---

## License

[MIT](LICENSE)
