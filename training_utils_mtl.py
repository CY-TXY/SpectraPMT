
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, matthews_corrcoef,
    balanced_accuracy_score, recall_score, precision_score,
    confusion_matrix, average_precision_score)
from lightning.pytorch.callbacks import Callback
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
class MultiTaskMetrics:
    def compute_task_metrics(y_true, y_prob, threshold=0.5):
        y_pred = (y_prob >= threshold).astype(int)
        metrics = {}
        try:
            metrics['AUC'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['AUC'] = 0.5
        metrics['ACC'] = accuracy_score(y_true, y_pred)
        metrics['F1'] = f1_score(y_true, y_pred, zero_division=0)
        metrics['MCC'] = matthews_corrcoef(y_true, y_pred)
        metrics['BA'] = balanced_accuracy_score(y_true, y_pred)
        metrics['Recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['Precision'] = precision_score(y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['TP'] = int(tp)
        metrics['TN'] = int(tn)
        metrics['FP'] = int(fp)
        metrics['FN'] = int(fn)
        return metrics


    def aggregate_to_chemical_level(smiles_list, y_true, y_prob, threshold=0.5, method='prob_avg', **kwargs):
        chem_data = defaultdict(lambda: {'probs': [], 'label': None})

        for i, smiles in enumerate(smiles_list):
            chem_data[smiles]['probs'].append(y_prob[i])
            chem_data[smiles]['label'] = y_true[i]

        chem_true = []
        chem_prob = []
        chem_pred = []

        if method == 'prob_avg':
            # 概率平均法
            for smiles, data in chem_data.items():
                probs = data['probs']
                avg_prob = np.mean(probs)
                chem_true.append(data['label'])
                chem_prob.append(avg_prob)
                chem_pred.append(1 if avg_prob >= threshold else 0)
        else:
            raise ValueError(f"Unknown method: {method}")
        return np.array(chem_true), np.array(chem_prob), np.array(chem_pred), chem_data

    def compute_chemical_level_metrics(smiles_list, y_true, y_prob, threshold=0.5, method='prob_avg', **kwargs):

        chem_true, chem_prob, chem_pred, chem_data = MultiTaskMetrics.aggregate_to_chemical_level(
            smiles_list, y_true, y_prob, threshold, method=method, **kwargs
        )

        metrics = {}
        metrics['num_chemicals'] = len(chem_data)

        try:
            metrics['chem_AUC'] = roc_auc_score(chem_true, chem_prob)
        except:
            metrics['chem_AUC'] = 0.5

        metrics['chem_ACC'] = accuracy_score(chem_true, chem_pred)
        metrics['chem_F1'] = f1_score(chem_true, chem_pred, zero_division=0)
        metrics['chem_MCC'] = matthews_corrcoef(chem_true, chem_pred)
        metrics['chem_BA'] = balanced_accuracy_score(chem_true, chem_pred)
        metrics['chem_Precision'] = precision_score(chem_true, chem_pred, zero_division=0)
        metrics['chem_Recall'] = recall_score(chem_true, chem_pred, zero_division=0)
        metrics['chem_Sensitivity'] = metrics['chem_Recall']  # 别名
        tn, fp, fn, tp = confusion_matrix(chem_true, chem_pred, labels=[0, 1]).ravel()
        metrics['chem_Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['chem_TP'] = int(tp)
        metrics['chem_TN'] = int(tn)
        metrics['chem_FP'] = int(fp)
        metrics['chem_FN'] = int(fn)
        return metrics
 

def evaluate_multi_task_model(
    model,
    val_loader,
    model_name,
    save_dir,
    train_loader=None,
    test_loader=None,
    task_names=['P1', 'P2', 'P3'],
    device='cuda',
    threshold_metric='recall_ba',
    min_ba=0.60,
    find_optimal_threshold=True
):
   
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    model.to(device)

    num_tasks = len(task_names)

    def collect_predictions(data_loader):
        all_probs = []
        all_labels = []
        all_smiles = []

        with torch.no_grad():
            for batch in data_loader:
                spectra, labels, smiles, indices, *extra = batch
                spectra = spectra.to(device)
                if extra and hasattr(model, 'encoder') and hasattr(model.encoder, 'precursor_encoder'):
                    precursor_mz = extra[0].to(device)
                    logits = model(spectra, precursor_mz)
                else:
                    logits = model(spectra)

                if isinstance(logits, tuple):
                    logits = logits[0]
                probs = torch.sigmoid(logits)

                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.numpy())
                all_smiles.extend(smiles)

        return np.concatenate(all_probs), np.concatenate(all_labels), all_smiles

    val_probs, val_labels, val_smiles = collect_predictions(val_loader)
    if train_loader is not None:
        train_probs, train_labels, train_smiles = collect_predictions(train_loader)
    if test_loader is not None:
        test_probs, test_labels, test_smiles = collect_predictions(test_loader)

    optimal_thresholds_spectrum = {}  
    optimal_thresholds_avg = {}
    if find_optimal_threshold:
        print(f"\n 各任务最优阈值搜索 (优化目标: {threshold_metric})")
        for i, task in enumerate(task_names):
            opt_thresh_spec, opt_score_spec, _ = MultiTaskMetrics.find_optimal_threshold(
                val_labels[:, i], val_probs[:, i],
                metric=threshold_metric, min_ba=min_ba
            )
            optimal_thresholds_spectrum[task] = opt_thresh_spec
            opt_thresh_avg, opt_score_avg, _ = ComprehensiveMetrics.find_optimal_threshold_chemical_level(
                val_smiles, val_labels[:, i], val_probs[:, i],
                metric=threshold_metric, min_ba=min_ba, aggregation_method='prob_avg'
            )
            optimal_thresholds_avg[task] = opt_thresh_avg
            print(f"\n   【{task}】")
            print(f"   质谱级别最优阈值: {opt_thresh_spec:.2f}")
            print(f"   化学品级别-概率平均法最优阈值: {opt_thresh_avg:.2f}")
    else:
        for task in task_names:
            optimal_thresholds_spectrum[task] = 0.5
            optimal_thresholds_avg[task] =0.5
    print("\n" + "=" * 80)
    print(f" {model_name} - 多任务评估结果")
    print("=" * 80)

    all_results = {}

    for i, task in enumerate(task_names):
        print(f"\n{'='*40}")
        print(f"任务: {task}")
        print(f"{'='*40}")

        opt_thresh_spec = optimal_thresholds_spectrum[task]
        opt_thresh_avg = optimal_thresholds_avg[task]
        opt_thresh_cons = optimal_thresholds_cons[task]

        if train_loader is not None:
            train_metrics_05 = MultiTaskMetrics.compute_task_metrics(train_labels[:, i], train_probs[:, i], threshold=0.5)
            train_chem_05 = MultiTaskMetrics.compute_chemical_level_metrics(
                train_smiles, train_labels[:, i], train_probs[:, i], threshold=0.5, method='prob_avg')

            print(f"\n【训练集 - 质谱级别 - 阈值=0.5】")
            print(f"  AUC: {train_metrics_05['AUC']:.4f}  ACC: {train_metrics_05['ACC']:.4f}  F1: {train_metrics_05['F1']:.4f}")

            print(f"\n【训练集 - 化学品级别 - 阈值=0.5】")
            print(f"  Chem AUC: {train_chem_05['chem_AUC']:.4f}  Chem BA: {train_chem_05['chem_BA']:.4f}")

        val_metrics_05 = MultiTaskMetrics.compute_task_metrics(val_labels[:, i], val_probs[:, i], threshold=0.5)
        val_metrics_opt_spec = MultiTaskMetrics.compute_task_metrics(val_labels[:, i], val_probs[:, i], threshold=opt_thresh_spec)
        val_metrics_opt_avg = MultiTaskMetrics.compute_task_metrics(val_labels[:, i], val_probs[:, i], threshold=opt_thresh_avg)

        print(f"  AUC: {val_metrics_05['AUC']:.4f}  ACC: {val_metrics_05['ACC']:.4f}  F1: {val_metrics_05['F1']:.4f}")
        print(f"  MCC: {val_metrics_05['MCC']:.4f}  BA: {val_metrics_05['BA']:.4f}")
        print(f"  Sens: {val_metrics_05['Recall']:.4f}  Spec: {val_metrics_05['Specificity']:.4f}")

        if find_optimal_threshold:
            print(f"\n【验证集 - 质谱级别 - 最优阈值={opt_thresh_spec:.2f}】")
            print(f"  AUC: {val_metrics_opt_spec['AUC']:.4f}  ACC: {val_metrics_opt_spec['ACC']:.4f}  F1: {val_metrics_opt_spec['F1']:.4f}")
            print(f"  MCC: {val_metrics_opt_spec['MCC']:.4f}  BA: {val_metrics_opt_spec['BA']:.4f}")
            print(f"  Sens: {val_metrics_opt_spec['Recall']:.4f}  Spec: {val_metrics_opt_spec['Specificity']:.4f}")

        val_chem_05_avg = MultiTaskMetrics.compute_chemical_level_metrics(
            val_smiles, val_labels[:, i], val_probs[:, i], threshold=0.5, method='prob_avg')
        val_chem_opt_avg = MultiTaskMetrics.compute_chemical_level_metrics(
            val_smiles, val_labels[:, i], val_probs[:, i], threshold=opt_thresh_avg, method='prob_avg')

        print(f"\n  [阈值=0.5]")
        print(f"  Num Chemicals:    {val_chem_05_avg['num_chemicals']}")
        print(f"  Chem AUC:         {val_chem_05_avg['chem_AUC']:.4f}")
        print(f"  Chem ACC:         {val_chem_05_avg['chem_ACC']:.4f}")
        print(f"  Chem F1:          {val_chem_05_avg['chem_F1']:.4f}")
        print(f"  Chem MCC:         {val_chem_05_avg['chem_MCC']:.4f}")
        print(f"  Chem BA:          {val_chem_05_avg['chem_BA']:.4f}")
        print(f"  Chem Precision:   {val_chem_05_avg['chem_Precision']:.4f}")
        print(f"  Chem Sensitivity: {val_chem_05_avg['chem_Sensitivity']:.4f}")
        print(f"  Chem Specificity: {val_chem_05_avg['chem_Specificity']:.4f}")
        print(f"  TP={val_chem_05_avg['chem_TP']}, TN={val_chem_05_avg['chem_TN']}, FP={val_chem_05_avg['chem_FP']}, FN={val_chem_05_avg['chem_FN']}")

        if find_optimal_threshold:
            print(f"\n  [最优阈值={opt_thresh_avg:.2f}]")
            print(f"  Chem AUC:         {val_chem_opt_avg['chem_AUC']:.4f}")
            print(f"  Chem ACC:         {val_chem_opt_avg['chem_ACC']:.4f}")
            print(f"  Chem F1:          {val_chem_opt_avg['chem_F1']:.4f}")
            print(f"  Chem MCC:         {val_chem_opt_avg['chem_MCC']:.4f}")
            print(f"  Chem BA:          {val_chem_opt_avg['chem_BA']:.4f}")
            print(f"  Chem Precision:   {val_chem_opt_avg['chem_Precision']:.4f}")
            print(f"  Chem Sensitivity: {val_chem_opt_avg['chem_Sensitivity']:.4f}")
            print(f"  Chem Specificity: {val_chem_opt_avg['chem_Specificity']:.4f}")
            print(f"  TP={val_chem_opt_avg['chem_TP']}, TN={val_chem_opt_avg['chem_TN']}, FP={val_chem_opt_avg['chem_FP']}, FN={val_chem_opt_avg['chem_FN']}")
        all_results[task] = {
            'optimal_threshold_spectrum': opt_thresh_spec,
            'optimal_threshold_avg': opt_thresh_avg,
            'val_spectrum_05': val_metrics_05,
            'val_spectrum_opt': val_metrics_opt_spec,
            'val_chem_prob_avg_05': val_chem_05_avg,
            'val_chem_prob_avg_opt': val_chem_opt_avg,
        }

        if train_loader is not None:
            all_results[task]['train_spectrum_05'] = train_metrics_05
            all_results[task]['train_chem_05'] = train_chem_05
        if test_loader is not None:
            test_metrics_opt_spec = MultiTaskMetrics.compute_task_metrics(
                test_labels[:, i], test_probs[:, i], threshold=opt_thresh_spec)

            print(f"\n【测试集 - 质谱级别 - 阈值={opt_thresh_spec:.2f}】")
            print(f"  AUC: {test_metrics_opt_spec['AUC']:.4f}  ACC: {test_metrics_opt_spec['ACC']:.4f}  F1: {test_metrics_opt_spec['F1']:.4f}")
            print(f"  MCC: {test_metrics_opt_spec['MCC']:.4f}  BA: {test_metrics_opt_spec['BA']:.4f}")
            print(f"  Sens: {test_metrics_opt_spec['Recall']:.4f}  Spec: {test_metrics_opt_spec['Specificity']:.4f}")

            test_chem_opt_avg = MultiTaskMetrics.compute_chemical_level_metrics(
                test_smiles, test_labels[:, i], test_probs[:, i],
                threshold=opt_thresh_avg, method='prob_avg')

            print(f"\n【测试集 - 化学品级别 - 概率平均法 - 阈值={opt_thresh_avg:.2f}】")
            print(f"  Num Chemicals:    {test_chem_opt_avg['num_chemicals']}")
            print(f"  Chem AUC:         {test_chem_opt_avg['chem_AUC']:.4f}")
            print(f"  Chem ACC:         {test_chem_opt_avg['chem_ACC']:.4f}")
            print(f"  Chem F1:          {test_chem_opt_avg['chem_F1']:.4f}")
            print(f"  Chem MCC:         {test_chem_opt_avg['chem_MCC']:.4f}")
            print(f"  Chem BA:          {test_chem_opt_avg['chem_BA']:.4f}")
            print(f"  Chem Precision:   {test_chem_opt_avg['chem_Precision']:.4f}")
            print(f"  Chem Sensitivity: {test_chem_opt_avg['chem_Sensitivity']:.4f}")
            print(f"  Chem Specificity: {test_chem_opt_avg['chem_Specificity']:.4f}")
            print(f"  TP={test_chem_opt_avg['chem_TP']}, TN={test_chem_opt_avg['chem_TN']}, FP={test_chem_opt_avg['chem_FP']}, FN={test_chem_opt_avg['chem_FN']}")

            all_results[task]['test_spectrum_opt'] = test_metrics_opt_spec
            all_results[task]['test_chem_prob_avg_opt'] = test_chem_opt_avg
 
    summary_data_avg = []
    for task in task_names:
        r = all_results[task]['val_chem_prob_avg_opt']
        summary_data_avg.append({
            'Task': task,
            'Threshold': all_results[task]['optimal_threshold_avg'],
            'AUC': r['chem_AUC'],
            'ACC': r['chem_ACC'],
            'F1': r['chem_F1'],
            'MCC': r['chem_MCC'],
            'BA': r['chem_BA'],
            'Sens': r['chem_Recall'],
            'Spec': r['chem_Specificity']
        })

    summary_df_avg = pd.DataFrame(summary_data_avg)
    print(summary_df_avg.to_string(index=False))

    avg_auc_avg = np.mean([all_results[t]['val_chem_prob_avg_opt']['chem_AUC'] for t in task_names])
    avg_ba_avg = np.mean([all_results[t]['val_chem_prob_avg_opt']['chem_BA'] for t in task_names])
    print(f"\n平均 AUC: {avg_auc_avg:.4f}")
    print(f"平均 BA: {avg_ba_avg:.4f}")


    if test_loader is not None:
        print("\n" + "=" * 80)
        print(" 多任务结果汇总 (测试集 - 使用验证集最优阈值)")
        print("=" * 80)

        print("\n【测试集 - 概率平均法】")
        test_summary_avg = []
        for task in task_names:
            r = all_results[task]['test_chem_prob_avg_opt']
            test_summary_avg.append({
                'Task': task,
                'Threshold': all_results[task]['optimal_threshold_avg'],
                'AUC': r['chem_AUC'],
                'ACC': r['chem_ACC'],
                'F1': r['chem_F1'],
                'MCC': r['chem_MCC'],
                'BA': r['chem_BA'],
                'Sens': r['chem_Recall'],
                'Spec': r['chem_Specificity']
            })

        test_df_avg = pd.DataFrame(test_summary_avg)
        print(test_df_avg.to_string(index=False))

        test_avg_auc_avg = np.mean([all_results[t]['test_chem_prob_avg_opt']['chem_AUC'] for t in task_names])
        test_avg_ba_avg = np.mean([all_results[t]['test_chem_prob_avg_opt']['chem_BA'] for t in task_names])
        print(f"\n平均 AUC: {test_avg_auc_avg:.4f}")
        print(f"平均 BA: {test_avg_ba_avg:.4f}")

    summary_path_avg = save_dir / f'{model_name}_summary_prob_avg.csv'
    summary_df_avg.to_csv(summary_path_avg, index=False)

    if test_loader is not None:
        test_summary_path_avg = save_dir / f'{model_name}_test_summary_prob_avg.csv'
        test_df_avg.to_csv(test_summary_path_avg, index=False)

        test_summary_path_cons = save_dir / f'{model_name}_test_summary_conservative.csv'
        test_df_cons.to_csv(test_summary_path_cons, index=False)

    for task in task_names:

        task_df_avg = pd.DataFrame([{
            'task': task,
            'method': 'prob_avg',
            'optimal_threshold': all_results[task]['optimal_threshold_avg'],
            **{f'val_spec_{k}': v for k, v in all_results[task]['val_spectrum_05'].items()},
            **{f'val_chem_{k}': v for k, v in all_results[task]['val_chem_prob_avg_opt'].items()}
        }])
        task_path_avg = save_dir / f'{model_name}_{task}_metrics_prob_avg.csv'
        task_df_avg.to_csv(task_path_avg, index=False)


        task_df_cons = pd.DataFrame([{
            'task': task,
            'method': 'conservative',
            'optimal_threshold': all_results[task]['optimal_threshold_cons'],
            **{f'val_spec_{k}': v for k, v in all_results[task]['val_spectrum_05'].items()},
            **{f'val_chem_{k}': v for k, v in all_results[task]['val_chem_conservative_opt'].items()}
        }])
        task_path_cons = save_dir / f'{model_name}_{task}_metrics_conservative.csv'
        task_df_cons.to_csv(task_path_cons, index=False)


    report_path = save_dir / f'{model_name}_evaluation_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"{model_name} Multi-Task Evaluation Report\n")
        f.write("=" * 80 + "\n\n")

        for task in task_names:
            f.write(f"\n{'='*40}\n")
            f.write(f"Task: {task}\n")
            f.write(f"{'='*40}\n")

            f.write(f"\n[概率平均法]\n")
            f.write(f"Optimal Threshold: {all_results[task]['optimal_threshold_avg']:.2f}\n\n")
            f.write("Validation Set - Chemical Level (Optimal Threshold):\n")
            for key, value in all_results[task]['val_chem_prob_avg_opt'].items():
                if isinstance(value, float):
                    f.write(f"  {key}: {value:.4f}\n")
                else:
                    f.write(f"  {key}: {value}\n")

            if test_loader is not None:
                f.write(f"\n[测试集 - 概率平均法 - 阈值={all_results[task]['optimal_threshold_avg']:.2f}]\n")
                for key, value in all_results[task]['test_chem_prob_avg_opt'].items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.4f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")

        f.write(f"\n{'='*80}\n")
        f.write("Summary\n")
        f.write(f"{'='*80}\n")
        f.write(f"\n[概率平均法]\n")
        f.write(f"Average AUC: {avg_auc_avg:.4f}\n")
        f.write(f"Average BA: {avg_ba_avg:.4f}\n")
 
        if test_loader is not None:
            f.write(f"\n{'='*80}\n")
            f.write("Test Set Summary (Using Validation Optimal Thresholds)\n")
            f.write(f"{'='*80}\n")
            f.write(f"\n[概率平均法]\n")
            f.write(f"Average AUC: {test_avg_auc_avg:.4f}\n")
            f.write(f"Average BA: {test_avg_ba_avg:.4f}\n")

    print(f"\n Results saved:")
    print(f"   - {summary_path_avg}")
    print(f"   - {summary_path_cons}")
    print(f"   - {report_path}")
    return all_results


class ComprehensiveMetrics(MultiTaskMetrics):

    @staticmethod
    def compute_all_metrics(y_true, y_prob, threshold=0.5):
        metrics = MultiTaskMetrics.compute_task_metrics(y_true, y_prob, threshold)
        # 添加 Sensitivity 作为 Recall 的别名
        metrics['Sensitivity'] = metrics['Recall']
        return metrics
    @staticmethod
    def find_optimal_threshold_chemical_level(smiles_list, y_true, y_prob, method='recall_ba', metric=None, min_ba=0.60, **kwargs):

        from collections import defaultdict

        if metric is not None:
            method = metric

        aggregation_method = kwargs.get('aggregation_method', 'prob_avg')
        vote_threshold = kwargs.get('vote_threshold', 0.3)
        prob_alert = kwargs.get('prob_alert', 0.8)
        chem_data = defaultdict(lambda: {'probs': [], 'label': None})
        for i, smiles in enumerate(smiles_list):
            chem_data[smiles]['probs'].append(y_prob[i])
            chem_data[smiles]['label'] = y_true[i]

        chem_true = []
        chem_prob = []
        for smiles, data in chem_data.items():
            chem_true.append(data['label'])
            chem_prob.append(np.mean(data['probs']))

        chem_true = np.array(chem_true)
        chem_prob = np.array(chem_prob)

        thresholds = np.arange(0.01, 0.98, 0.02)
        best_threshold = 0.5
        best_score = -1
        all_results = []

        for thresh in thresholds:
            if aggregation_method == 'prob_avg':
                chem_pred = (chem_prob >= thresh).astype(int)
            elif aggregation_method == 'conservative':
                chem_pred = []
                for smiles, data in chem_data.items():
                    probs = np.array(data['probs'])
                    avg_prob = np.mean(probs)
                    votes = np.sum(probs >= thresh)
                    vote_ratio = votes / len(probs)
                    has_high_prob = np.any(probs >= prob_alert)

                    if has_high_prob or vote_ratio >= vote_threshold:
                        chem_pred.append(1)
                    else:
                        chem_pred.append(0)
                chem_pred = np.array(chem_pred)
            else:
                raise ValueError(f"Unknown aggregation_method: {aggregation_method}")

            tn, fp, fn, tp = confusion_matrix(chem_true, chem_pred, labels=[0, 1]).ravel()
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            ba = (recall + spec) / 2

            if method == 'f1':
                score = f1_score(chem_true, chem_pred, zero_division=0)
            elif method == 'ba':
                score = ba
            elif method == 'mcc':
                score = matthews_corrcoef(chem_true, chem_pred)
            elif method == 'recall_ba':
                score = recall if ba >= min_ba else -1
            else:
                score = f1_score(chem_true, chem_pred, zero_division=0)

            all_results.append({
                'threshold': thresh,
                'score': score,
                'chem_Recall': recall,
                'chem_Specificity': spec,
                'chem_BA': ba,
                'recall': recall,
                'specificity': spec,
                'ba': ba
            })
            if score > best_score:
                best_score = score
                best_threshold = thresh
        if method == 'recall_ba' and best_score < 0:
            best_score = -1
            for result in all_results:
                if result['ba'] > best_score:
                    best_score = result['ba']
                    best_threshold = result['threshold']
        return best_threshold, best_score, all_results
