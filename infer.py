"""
供应链关系推理脚本
用法：
  单对预测：python infer.py --model checkpoints/best_model.pdparams --entity1 钢铁冶炼 --entity2 汽车制造
  批量预测：python infer.py --model checkpoints/best_model.pdparams --pairs "钢铁冶炼,汽车制造" "半导体,手机"
"""

import argparse
from typing import List, Tuple

import paddle
from paddlenlp.transformers import BertModel, BertTokenizer

LABEL_MAP = {"下游": 0, "其他": 1, "上游": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


class RelationExtractionModel(paddle.nn.Layer):
    def __init__(self, pretrained_model, num_classes, dropout_prob=0.1):
        super().__init__()
        self.bert = pretrained_model
        self.dropout = paddle.nn.Dropout(dropout_prob)
        self.classifier = paddle.nn.Linear(768, num_classes)

    def forward(self, input_ids, token_type_ids):
        _, pooled = self.bert(input_ids, token_type_ids=token_type_ids)
        return self.classifier(self.dropout(pooled))


def load_model(model_path: str) -> Tuple[RelationExtractionModel, BertTokenizer]:
    device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
    paddle.set_device(device)

    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    bert = BertModel.from_pretrained('bert-base-chinese')
    model = RelationExtractionModel(bert, len(LABEL_MAP))
    model.set_state_dict(paddle.load(model_path))
    model.eval()
    return model, tokenizer


def predict(entity1: str, entity2: str, model: RelationExtractionModel,
            tokenizer: BertTokenizer) -> List[Tuple[str, float]]:
    """返回按置信度降序排列的 [(relation, prob)] 列表"""
    text = f"[CLS]{entity1}[SEP]{entity2}[SEP]"
    encoded = tokenizer(text, max_length=128, padding='max_length', truncation=True)
    input_ids = paddle.to_tensor([encoded['input_ids']], dtype='int64')
    token_type_ids = paddle.to_tensor([encoded['token_type_ids']], dtype='int64')

    with paddle.no_grad():
        logits = model(input_ids, token_type_ids)
        probs = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]

    results = [(ID_TO_LABEL[i], float(probs[i])) for i in range(len(probs))]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def print_result(entity1: str, entity2: str, results: List[Tuple[str, float]]):
    print(f"\n{entity1}  →  {entity2}")
    print(f"{'关系':^8} {'置信度':>8}")
    print("-" * 20)
    for relation, prob in results:
        marker = " ✓" if relation == results[0][0] else ""
        print(f"{relation:^8} {prob:>8.4f}{marker}")


def main():
    parser = argparse.ArgumentParser(description='供应链关系推理')
    parser.add_argument('--model', required=True, help='模型权重路径 (.pdparams)')
    parser.add_argument('--entity1', help='实体1（单对预测）')
    parser.add_argument('--entity2', help='实体2（单对预测）')
    parser.add_argument('--pairs', nargs='+', help='批量预测，格式："实体1,实体2"')
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)

    entity_pairs: List[Tuple[str, str]] = []
    if args.entity1 and args.entity2:
        entity_pairs.append((args.entity1, args.entity2))
    if args.pairs:
        for pair in args.pairs:
            parts = pair.split(',')
            if len(parts) == 2:
                entity_pairs.append((parts[0].strip(), parts[1].strip()))

    if not entity_pairs:
        parser.error("请通过 --entity1/--entity2 或 --pairs 指定预测对象")

    for e1, e2 in entity_pairs:
        results = predict(e1, e2, model, tokenizer)
        print_result(e1, e2, results)


if __name__ == "__main__":
    main()
