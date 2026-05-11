# supply-chain-bert

基于 **bert-base-chinese** 的中文供应链（产业链）关系分类模型。

给定两个行业/产品实体，模型判断它们之间的供应链关系：

| 标签 | 含义 |
|------|------|
| 上游 | entity1 为 entity2 提供原材料或服务 |
| 下游 | entity1 使用 entity2 的产品或服务 |
| 其他 | 竞争、互补、监管等非直接上下游关系 |

## 资源

- **代码**：[github.com/wuhongfei121364/supply-chain-bert](https://github.com/wuhongfei121364/supply-chain-bert)
- **数据集**：[huggingface.co/datasets/flipped121364/supply-chain-triplets](https://huggingface.co/datasets/flipped121364/supply-chain-triplets)
- **模型权重**：[huggingface.co/flipped121364/supply-chain-bert](https://huggingface.co/flipped121364/supply-chain-bert)

## 环境

```bash
pip install paddlepaddle paddlenlp scikit-learn numpy
# 或
pip install -r requirements.txt
```

## 快速开始

### 推理

```bash
# 单对预测
python infer.py --model checkpoints/best_model.pdparams \
    --entity1 钢铁冶炼 --entity2 汽车制造

# 批量预测
python infer.py --model checkpoints/best_model.pdparams \
    --pairs "钢铁冶炼,汽车制造" "半导体材料制造,集成电路制造"
```

输出示例：
```
钢铁冶炼  →  汽车制造
 关系     置信度
--------------------
 上游     0.9821 ✓
 其他     0.0124
 下游     0.0055
```

### 训练

```bash
# 使用示例数据（data/sample_train.txt，100条）
python train.py --data_path data/sample_train.txt --epochs 5

# 使用完整数据集（从 HuggingFace 下载后）
python train.py --data_path data/train.txt --epochs 20 --batch_size 32
```

训练数据格式（CSV，每行一条三元组）：
```
钢铁冶炼,上游,汽车制造
汽车制造,下游,钢铁工业
传统能源,其他,新能源
```

### 评估

```bash
python evaluate.py \
    --model checkpoints/best_model.pdparams \
    --data data/industry_test.json \
    --sample 1000 --method stratified
```

### 生成示例数据

```bash
python generate_data.py --output data/industry_triplets.json
```

## 数据集

完整训练集（~51 万条三元组）和测试集发布在 HuggingFace：

```python
from datasets import load_dataset
ds = load_dataset("wuhongfei/supply-chain-triplets")
```

数据来源：行业知识图谱三元组，覆盖能源、化工、电子、建材、医药、食品、机械等产业链。

## 模型

| 指标 | 值 |
|------|----|
| 基础模型 | bert-base-chinese |
| 分类头 | Linear(768 → 3) |
| 训练集 | ~51 万条三元组 |
| 验证准确率 | — |

从 HuggingFace 下载预训练权重：

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("wuhongfei/supply-chain-bert", "best_model.pdparams")
```

## 文件结构

```
supply-chain-bert/
├── train.py           # 训练脚本
├── infer.py           # 推理脚本
├── evaluate.py        # 评估脚本
├── generate_data.py   # 示例三元组生成器
├── requirements.txt
└── data/
    └── sample_train.txt   # 100 条示例数据
```

## License

MIT
