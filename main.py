import os
import torch
import torch.nn as nn
import torchvision.models as models
from opensoundscape.ml.cnn import CNN, register_model_cls
from opensoundscape.ml.cnn_architectures import register_arch
from pathlib import Path
import numpy as np
import random
from glob import glob
from opensoundscape.annotations import BoxedAnnotations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score)
import warnings

from models import RGNet50


warnings.filterwarnings("ignore")

torch.manual_seed(0)
random.seed(0)

@register_arch
def rgnet50(num_classes, num_channels=1):
    return RGNet50(num_classes=num_classes, num_channels=num_channels)

@register_model_cls
class RISENet_ResNet50_CNN(CNN):
    def __init__(self, architecture, classes, sample_duration):
        super().__init__(
            architecture='rist50',
            classes=classes,
            sample_duration=sample_duration
        )
    def _train_epoch(self, train_loader, wandb_session=None, progress_bar=True):
        # 保存真实标签和预测概率的列表
        all_true_labels = []
        all_pred_probabilities = []
        sample_ids = []

        train_metrics = super()._train_epoch(train_loader, wandb_session, progress_bar)

        # 设置模型为训练模式
        self.network.train()

        for batch_idx, (batch_tensors, batch_labels) in enumerate(train_loader):
            batch_tensors, batch_labels = batch_tensors.to(self.device), batch_labels.to(self.device)
            outputs = self.network(batch_tensors)

            for i in range(len(batch_labels)):
                sample_ids.append(f"train_batch_{batch_idx}_sample_{i}")

            # 保存真实值和预测概率
            all_true_labels.extend(batch_labels.cpu().numpy())
            all_pred_probabilities.extend(outputs.detach().cpu().numpy())

        train_labels_path = train_folder / f"train_epoch_{self.current_epoch}_labels.csv"
        true_labels_df = pd.DataFrame(all_true_labels,
                                      columns=[f'true_label_{i}' for i in range(len(self.classes))])
        pred_probs_df = pd.DataFrame(all_pred_probabilities,
                                     columns=[f'pred_prob_{i}' for i in range(len(self.classes))])
        df = pd.concat([pd.Series(sample_ids, name='sample_id'), true_labels_df, pred_probs_df], axis=1)
        df.to_csv(train_labels_path, index=False)

        # 打印训练损失和准确率
        print(f"Epoch {self.current_epoch} - Training Metrics:")
        print(f"  Loss: {self.loss_hist[self.current_epoch]}")
        for metric, value in train_metrics.items():
            print(f"  {metric}: {value:.4f}")

        return train_metrics

    def run_validation(self, validation_df, progress_bar=True, **kwargs):
        # 创建 DataLoader
        validation_loader = self.predict_dataloader(validation_df, **kwargs)

        # 保存真实标签和预测概率的列表
        all_true_labels = []
        all_pred_probabilities = []
        sample_ids = []

        # 设置模型为评估模式
        self.network.eval()

        val_loss = []
        with torch.no_grad():
            for batch_idx, (batch_tensors, batch_labels) in enumerate(validation_loader):
                batch_tensors, batch_labels = batch_tensors.to(self.device), batch_labels.to(self.device)
                outputs = self.network(batch_tensors)
                loss = self.loss_fn(outputs, batch_labels)
                val_loss.append(loss.item())

                # 假设每个样本有唯一的标识符（这里我们用 batch_idx 来代替作为示例）
                for i in range(len(batch_labels)):
                    sample_ids.append(f"val_batch_{batch_idx}_sample_{i}")

                # 保存真实值和预测概率
                all_true_labels.extend(batch_labels.cpu().numpy())
                all_pred_probabilities.extend(outputs.detach().cpu().numpy())

        avg_val_loss = np.mean(val_loss)

        # 打印验证损失和准确率
        print(f"Epoch {self.current_epoch} - Validation Metrics:")
        print(f"  Loss: {avg_val_loss:.4f}")

        val_metrics = super().run_validation(validation_df, progress_bar, **kwargs)
        for metric, value in val_metrics.items():
            print(f"  {metric}: {value:.4f}")

        val_labels_path = val_folder / f"val_epoch_{self.current_epoch}_labels.csv"
        true_labels_df = pd.DataFrame(all_true_labels,
                                      columns=[f'true_label_{i}' for i in range(len(self.classes))])
        pred_probs_df = pd.DataFrame(all_pred_probabilities,
                                     columns=[f'pred_prob_{i}' for i in range(len(self.classes))])
        df = pd.concat([pd.Series(sample_ids, name='sample_id'), true_labels_df, pred_probs_df], axis=1)
        df.to_csv(val_labels_path, index=False)

        return val_metrics

def prepare_data():
    # 设置数据集所在的目录

    dataset_path = Path("frog_data6000/")
    # print(dataset_path.resolve())

    # 获取所有标注表文件的列表
    selection_files = glob(f"{dataset_path}/annotation_Files/*/*/*.txt")

    # 创建对应的音频文件列表（与Raven文件名相同，但扩展名不同）
    audio_files = [f.replace('annotation_Files', 'wav_Files').replace('.Table.1.selections.txt', '.wav') for f in
                   selection_files]
    # D:\file\Codes\python\opensoundscapeTest\frog_data\annotation_Files\202107W12_\S4A14196_20210701_010000\S4A14196_20210701_010000_01.Table.1.selections.txt
    # 创建一个标注的 DataFrame
    annotations = BoxedAnnotations.from_raven_files(
        raven_files=selection_files,
        audio_files=audio_files,
        annotation_column='annotation'
    ) 
    # annotations.to_csv("./testsave/annotations2.csv")

    # 参数设置
    clip_duration = 3  # 剪辑时长为 3 秒
    clip_overlap = 0  # 剪辑重叠设置为 0 秒
    min_label_overlap = 0.1  # 最小标注重叠比例设置为 25%
    Annotation_of_interest = ["zhaoshui", "xiaotuan", "nizi"]  # 感兴趣的物种

    # 创建 one-hot 编码的标签 DataFrame
    clip_labels = annotations.clip_labels(
        clip_duration=clip_duration,
        clip_overlap=clip_overlap,
        min_label_overlap=min_label_overlap,
        class_subset=Annotation_of_interest  # 如果想包含所有物种，可以注释掉这一行
    )
    # clip_labels.to_csv("./frog_data6000/noise_balance/clip_labels.csv")
    # 添加 `noise` 列，表示当前片段是否为纯噪声
    # 如果 `zhaoshui`, `xiaotuan`, `nizi` 列均为 False，则为纯噪声 (noise)，新列 noise 为 True，否则为 False
    clip_labels['noise'] = clip_labels[['zhaoshui', 'xiaotuan', 'nizi']].sum(axis=1) == 0

    # 将 `noise` 列设为布尔值类型 (True/False)
    clip_labels['noise'] = clip_labels['noise'].astype(bool)

    # 获取全部都是 `False` 的行（即只有 `noise` 为 `True` 的行）
    false_rows = clip_labels[clip_labels[['zhaoshui', 'xiaotuan', 'nizi']].sum(axis=1) == 0]

    false_rows_sampled = false_rows.sample(n=4500, random_state=0)

    # 获取非 `noise` 的行（即 `zhaoshui`, `xiaotuan`, `nizi` 至少有一个为 `True` 的行）
    non_false_rows = clip_labels[clip_labels[['zhaoshui', 'xiaotuan', 'nizi']].sum(axis=1) > 0]

    # 将采样后的 `noise` 行和非 `noise` 行组合成最终的 DataFrame
    clip_labels_with_noise = pd.concat([non_false_rows, false_rows_sampled])

    # 确保列的顺序和原来一致
    columns_order = list(clip_labels.columns)
    clip_labels_with_noise = clip_labels_with_noise[columns_order]
    # clip_labels_with_noise.to_csv("./frog_data6000/noise_balance/clip_labels_with_noise.csv")
    # clip_labels_with_noise.to_csv("./base/clip_labels_with_noise1.csv")

    # 使用 train_test_split 随机抽取 10% 的数据作为测试集
    train_and_val_set, test_set = train_test_split(
        clip_labels_with_noise,
        test_size=0.1,
        random_state=0  # 设置随机种子以确保结果可复现
    )
    # 再从训练验证集划分出 10% 的验证集（即 10% 的整体数据）
    train_df, valid_df = train_test_split(
        train_and_val_set,
        test_size=1 / 9,  # 相当于总数据的 10%
        random_state=0
    )
    # train_df.to_csv("./frog_data6000/noise_balance/train_df1.1.csv")
    # valid_df.to_csv("./frog_data6000/noise_balance/val_df1.1csv")
    # test_set.to_csv("./frog_data6000/noise_balance/test_set1.1csv")

    return train_df, valid_df, test_set, clip_duration

def run_test(model, test_set, classes, checkpoint_folder):
    # 创建输出目录
    test_folder = checkpoint_folder / "test"
    index_folder = checkpoint_folder / "index"
    img_folder = checkpoint_folder / "img"
    test_folder.mkdir(exist_ok=True)  # 如果文件夹已存在则不会报错
    index_folder.mkdir(exist_ok=True)
    img_folder.mkdir(exist_ok=True)

    # 预测测试集
    test_scores = model.predict(test_set, activation_layer='sigmoid')
    y_true = test_set[classes].values
    y_pred = test_scores.values

    # 生成样本ID（假设test_set的index是音频文件名）
    sample_ids = test_set.index.tolist()

    # 创建DataFrame保存结果
    true_labels_df = pd.DataFrame(y_true, columns=[f'true_{c}' for c in classes])
    pred_probs_df = pd.DataFrame(y_pred, columns=[f'pred_{c}' for c in classes])

    # 合并结果
    result_df = pd.DataFrame({'sample_id': sample_ids})
    result_df = pd.concat([result_df, true_labels_df, pred_probs_df], axis=1)

    # 保存到文件
    test_result_path = test_folder / "test_results.csv"
    result_df.to_csv(test_result_path, index=False)
    print(f"测试结果已保存至：{test_result_path}")

    # 计算各分类指标
    metrics = {
        "Precision": [],
        "Recall": [],
        "F1 Score": [],
        "Accuracy": []  # 新增准确率指标
    }
    for i, class_name in enumerate(classes):
        true_labels = y_true[:, i]
        pred_labels = (y_pred[:, i] > 0.5).astype(int)

        metrics["Precision"].append(precision_score(true_labels, pred_labels))
        metrics["Recall"].append(recall_score(true_labels, pred_labels))
        metrics["F1 Score"].append(f1_score(true_labels, pred_labels))
        metrics["Accuracy"].append(accuracy_score(true_labels, pred_labels))  # 新增计算准确率

    # 保存指标结果
    metrics_df = pd.DataFrame({
        "Class": classes,
        **metrics
    })
    metrics_df.to_csv(index_folder / "metrics.csv", index=False)

    print("测试完成，结果保存在:", checkpoint_folder)


# 计算训练集的批次数量
batch_size = 64

if __name__ == "__main__":
    # 准备数据（保持不变）
    train_df, valid_df, test_set, clip_duration = prepare_data()
    classes = list(train_df.columns)

    model = RGNet50(
        architecture='rgnet50',
        classes=classes,
        sample_duration=clip_duration
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print(f'model.device is: {model.device}')

    # 创建存储模型训练检查点的文件夹
    checkpoint_folder = Path("riseGru")
    train_folder = checkpoint_folder / "train"
    val_folder = checkpoint_folder / "val"
    checkpoint_folder.mkdir(exist_ok=True)  # 如果文件夹已存在则不会报
    train_folder.mkdir(exist_ok=True)  # 如果文件夹已存在则不会报错
    val_folder.mkdir(exist_ok=True)  # 如果文件夹已存在则不会报错

    # 启动训练（参数保持不变）
    model.train(
        train_df,
        valid_df,
        epochs=50,
        batch_size=64,
        save_interval=10,
        save_path=checkpoint_folder
    )

    # 测试代码保持不变
    print("\n开始自动测试...")
    run_test(model, test_set, classes, checkpoint_folder)