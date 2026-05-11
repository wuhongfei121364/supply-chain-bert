"""
模型评估脚本
用法：
  python evaluate.py --model checkpoints/best_model.pdparams --data data/industry_test.json
  python evaluate.py --model checkpoints/best_model.pdparams --data data/industry_test.json --sample 500 --method stratified
"""

import os
import json
import argparse
import random
from collections import defaultdict, Counter

os.environ['GLOG_minloglevel'] = '3'
from paddlenlp.utils.log import logger as paddle_logger
paddle_logger.set_level("ERROR")

import numpy as np
import paddle
from paddlenlp.transformers import BertModel, BertTokenizer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support,
)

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


class Evaluator:
    def __init__(self, model_path: str):
        device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
        paddle.set_device(device)
        print(f"设备: {device}")

        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        bert = BertModel.from_pretrained('bert-base-chinese')
        self.model = RelationExtractionModel(bert, len(LABEL_MAP))
        self.model.set_state_dict(paddle.load(model_path))
        self.model.eval()

    def predict_one(self, entity1: str, entity2: str) -> dict:
        text = f"[CLS]{entity1}[SEP]{entity2}[SEP]"
        encoded = self.tokenizer(text, max_length=128, padding='max_length', truncation=True)
        input_ids = paddle.to_tensor([encoded['input_ids']], dtype='int64')
        token_type_ids = paddle.to_tensor([encoded['token_type_ids']], dtype='int64')

        with paddle.no_grad():
            logits = self.model(input_ids, token_type_ids)
            probs = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]

        pred_id = int(np.argmax(probs))
        return {
            'predicted_id': pred_id,
            'predicted_label': ID_TO_LABEL[pred_id],
            'confidence': float(probs[pred_id]),
        }

    def evaluate(self, test_data: list) -> tuple:
        """test_data: [(entity1, entity2, true_label), ...]"""
        results = []
        print(f"评估 {len(test_data)} 条样本...")
        for i, (e1, e2, true_label) in enumerate(test_data):
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(test_data)}")
            pred = self.predict_one(e1, e2)
            true_id = LABEL_MAP.get(true_label, -1)
            results.append({
                'entity1': e1,
                'entity2': e2,
                'true_label': true_label,
                'true_id': true_id,
                'pred_id': pred['predicted_id'],
                'pred_label': pred['predicted_label'],
                'confidence': pred['confidence'],
                'correct': true_id == pred['predicted_id'],
            })

        valid = [r for r in results if r['true_id'] != -1]
        y_true = [r['true_id'] for r in valid]
        y_pred = [r['pred_id'] for r in valid]

        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
        class_report = classification_report(y_true, y_pred, target_names=list(LABEL_MAP.keys()), output_dict=True)
        cm = confusion_matrix(y_true, y_pred)

        confidences = [r['confidence'] for r in valid]
        correct_conf = [r['confidence'] for r in valid if r['correct']]
        wrong_conf = [r['confidence'] for r in valid if not r['correct']]

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'class_report': class_report,
            'confusion_matrix': cm,
            'mean_confidence': float(np.mean(confidences)),
            'mean_correct_confidence': float(np.mean(correct_conf)) if correct_conf else 0,
            'mean_wrong_confidence': float(np.mean(wrong_conf)) if wrong_conf else 0,
        }
        return results, metrics

    @staticmethod
    def print_report(results: list, metrics: dict):
        labels = list(LABEL_MAP.keys())
        print("\n" + "=" * 60)
        print("模型评估报告")
        print("=" * 60)
        print(f"\n总体指标:")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1       : {metrics['f1']:.4f}")

        print(f"\n各类别指标:")
        for lbl in labels:
            if lbl in metrics['class_report']:
                r = metrics['class_report'][lbl]
                print(f"  {lbl}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1-score']:.4f} N={r['support']}")

        print(f"\n混淆矩阵 (行=真实, 列=预测):")
        cm = metrics['confusion_matrix']
        print(f"{'':8}", end="")
        for lbl in labels:
            print(f"{lbl:>6}", end="")
        print()
        for i, lbl in enumerate(labels):
            print(f"{lbl:<8}", end="")
            for j in range(len(labels)):
                print(f"{cm[i][j]:>6}", end="")
            print()

        print(f"\n置信度分析:")
        print(f"  平均置信度        : {metrics['mean_confidence']:.4f}")
        print(f"  正确预测平均置信度: {metrics['mean_correct_confidence']:.4f}")
        print(f"  错误预测平均置信度: {metrics['mean_wrong_confidence']:.4f}")

        errors = [r for r in results if r['true_id'] != -1 and not r['correct']]
        if errors:
            print(f"\n错误样本（共 {len(errors)} 个，展示前 5）:")
            for r in errors[:5]:
                print(f"  {r['entity1']} -> {r['entity2']}: 真实={r['true_label']} 预测={r['pred_label']} 置信度={r['confidence']:.4f}")

        print("=" * 60)


def load_test_data(path: str, sample: int, method: str, seed: int) -> list:
    with open(path, 'r', encoding='utf-8') as f:
        triplets = json.load(f)
    print(f"原始数据: {len(triplets)} 条")

    if len(triplets) <= sample:
        sampled = triplets
    elif method == 'stratified':
        groups = defaultdict(list)
        for t in triplets:
            if len(t) == 3:
                groups[t[1]].append(t)
        random.seed(seed)
        per = sample // len(groups)
        sampled = []
        for grp in groups.values():
            sampled.extend(random.sample(grp, min(per, len(grp))))
    else:
        random.seed(seed)
        sampled = random.sample(triplets, sample)

    data = []
    for t in sampled:
        if len(t) == 3:
            data.append((t[0], t[2], t[1]))  # (entity1, entity2, relation)
    print(f"采样后: {len(data)} 条")
    dist = Counter(rel for _, _, rel in data)
    for lbl, cnt in dist.items():
        print(f"  {lbl}: {cnt} ({cnt/len(data)*100:.1f}%)")
    return data


def main():
    parser = argparse.ArgumentParser(description='供应链关系模型评估')
    parser.add_argument('--model', required=True, help='模型权重路径 (.pdparams)')
    parser.add_argument('--data', required=True, help='测试数据路径 (JSON)')
    parser.add_argument('--sample', type=int, default=1000, help='采样数量')
    parser.add_argument('--method', choices=['random', 'stratified'], default='stratified')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    test_data = load_test_data(args.data, args.sample, args.method, args.seed)
    valid_labels = set(LABEL_MAP.keys())
    test_data = [(e1, e2, rel) for e1, e2, rel in test_data if rel in valid_labels]

    evaluator = Evaluator(args.model)
    results, metrics = evaluator.evaluate(test_data)
    evaluator.print_report(results, metrics)


if __name__ == "__main__":
    main()
