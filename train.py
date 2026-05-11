"""
供应链关系分类模型训练脚本
基于 bert-base-chinese 的上下游关系三分类：上游 / 下游 / 其他
"""

import os
import time
import logging
import argparse
from datetime import datetime

os.environ['GLOG_minloglevel'] = '2'

import paddle
from paddlenlp.transformers import BertModel, BertTokenizer
from sklearn.model_selection import train_test_split
from paddle.io import DataLoader
from paddle.optimizer.lr import LinearWarmup


def setup_logger(log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )
    return logging.getLogger()


logger = setup_logger()


def read_data(file_path):
    """读取 CSV 格式三元组文件：entity1,relation,entity2"""
    texts, relations = [], []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) != 3:
                continue
            entity1, relation, entity2 = parts
            texts.append(f"[CLS]{entity1}[SEP]{entity2}[SEP]")
            relations.append(relation)

    label_map = {label: idx for idx, label in enumerate(sorted(set(relations)))}
    labels = [label_map[r] for r in relations]

    logger.info(f"数据集大小: {len(texts)} 条")
    logger.info(f"关系类别: {label_map}")
    return texts, labels, label_map


class RelationDataset(paddle.io.Dataset):
    def __init__(self, texts, labels, tokenizer, max_seq_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx], max_seq_len=self.max_seq_len, pad_to_max_seq_len=True
        )
        return {
            'input_ids': paddle.to_tensor(encoded['input_ids'], dtype='int64'),
            'token_type_ids': paddle.to_tensor(encoded['token_type_ids'], dtype='int64'),
            'labels': paddle.to_tensor(self.labels[idx], dtype='int64'),
        }

    def __len__(self):
        return len(self.texts)


class RelationExtractionModel(paddle.nn.Layer):
    def __init__(self, pretrained_model, num_classes, dropout_prob=0.1):
        super().__init__()
        self.bert = pretrained_model
        self.dropout = paddle.nn.Dropout(dropout_prob)
        self.classifier = paddle.nn.Linear(768, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, layer):
        if isinstance(layer, paddle.nn.Linear):
            layer.weight.set_value(
                paddle.tensor.normal(mean=0.0, std=0.02, shape=layer.weight.shape)
            )
            if layer.bias is not None:
                layer.bias.set_value(paddle.zeros_like(layer.bias))

    def forward(self, input_ids, token_type_ids):
        _, pooled = self.bert(input_ids, token_type_ids=token_type_ids)
        return self.classifier(self.dropout(pooled))


def make_loader(dataset, mode='train', batch_size=32):
    if mode == 'train':
        sampler = paddle.io.DistributedBatchSampler(dataset, batch_size=batch_size, shuffle=True)
    else:
        sampler = paddle.io.BatchSampler(dataset, batch_size=batch_size, shuffle=False)
    return DataLoader(dataset=dataset, batch_sampler=sampler)


def train(args):
    paddle.seed(42)
    logger.info(f"训练配置: {vars(args)}")

    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    bert = BertModel.from_pretrained('bert-base-chinese')

    texts, labels, label_map = read_data(args.data_path)
    texts_train, texts_val, labels_train, labels_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    logger.info(f"训练集: {len(texts_train)}, 验证集: {len(texts_val)}")

    train_loader = make_loader(
        RelationDataset(texts_train, labels_train, tokenizer, args.max_seq_len),
        mode='train', batch_size=args.batch_size
    )
    val_loader = make_loader(
        RelationDataset(texts_val, labels_val, tokenizer, args.max_seq_len),
        mode='eval', batch_size=args.batch_size
    )

    model = RelationExtractionModel(bert, len(label_map))

    num_steps = len(train_loader) * args.epochs
    warmup_steps = int(num_steps * args.warmup_proportion)

    lr_scheduler = LinearWarmup(
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        start_lr=0.0,
        end_lr=args.lr,
    )
    decay_params = [
        p.name for n, p in model.named_parameters()
        if not any(nd in n for nd in ['bias', 'norm'])
    ]
    optimizer = paddle.optimizer.AdamW(
        learning_rate=lr_scheduler,
        parameters=model.parameters(),
        weight_decay=args.weight_decay,
        apply_decay_param_fun=lambda x: x in decay_params,
    )
    criterion = paddle.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        t0 = time.time()

        for batch_id, batch in enumerate(train_loader):
            logits = model(batch['input_ids'], batch['token_type_ids'])
            loss = criterion(logits, batch['labels'])
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.clear_grad()

            total_loss += loss.numpy().item()
            pred = paddle.argmax(logits, axis=1)
            correct += (pred == batch['labels']).sum().item()
            total += len(batch['labels'])

            if batch_id % 100 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{args.epochs} Batch {batch_id}/{len(train_loader)} "
                    f"Loss: {loss.numpy().item():.4f} LR: {optimizer.get_lr():.2e}"
                )

        train_acc = correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with paddle.no_grad():
            for batch in val_loader:
                logits = model(batch['input_ids'], batch['token_type_ids'])
                pred = paddle.argmax(logits, axis=1)
                val_correct += (pred == batch['labels']).sum().numpy()[0]
                val_total += len(batch['labels'])
        val_acc = val_correct / val_total

        logger.info(
            f"Epoch {epoch+1} | train_loss={total_loss/len(train_loader):.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
            f"time={time.time()-t0:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            paddle.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pdparams'))
            logger.info(f"  => 保存最优模型 val_acc={val_acc:.4f}")

    logger.info(f"训练完成，最优验证准确率: {best_val_acc:.4f}")
    return model, label_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='data/sample_train.txt')
    parser.add_argument('--save_dir', default='checkpoints')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_seq_len', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_proportion', type=float, default=0.1)
    args = parser.parse_args()
    train(args)
