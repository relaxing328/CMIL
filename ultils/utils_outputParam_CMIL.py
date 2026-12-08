import numpy as np
import openpyxl
import os


def calculate_mean_std_results(bAccuracy, f1, time,
                               label_cost, random_num, predict_uncert_num):
    bAccuracy_mean = np.mean(bAccuracy)
    bAccuracy_std = np.std(bAccuracy)
    f1_mean = np.mean(f1)
    f1_std = np.std(f1)
    time_mean = np.mean(time)
    time_std = np.std(time)
    label_cost_mean = np.mean(label_cost)
    label_cost_std = np.std(label_cost)
    random_num_mean = np.mean(random_num)
    random_num_std = np.std(random_num)
    predict_uncert_num_mean = np.mean(predict_uncert_num)
    predict_uncert_num_std = np.std(predict_uncert_num)

    # 存储结果
    results_dict = {
        'bAccuracy_mean': bAccuracy_mean,
        'bAccuracy_std': bAccuracy_std,
        'f1_mean': f1_mean,
        'f1_std': f1_std,
        'time_mean': time_mean,
        'time_std': time_std,
        'label_cost_mean': label_cost_mean,
        'label_cost_std': label_cost_std,
        'random_num_mean': random_num_mean,
        'random_num_std': random_num_std,
        'predict_uncert_num_mean': predict_uncert_num_mean,
        'predict_uncert_num_std': predict_uncert_num_std
    }

    performance_results = np.array([bAccuracy_mean, bAccuracy_std,
        f1_mean, f1_std, time_mean, time_std,
        label_cost_mean, label_cost_std, random_num_mean, random_num_std,
        predict_uncert_num_mean, predict_uncert_num_std
    ])

    return results_dict, performance_results


def save_mean_metrics_to_sheets(result_merge_metric, data_name, data_index,
                                param_idx, params, results_dict):
    dir_path = os.path.dirname(result_merge_metric)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    metric_mapping = {
        'bAcc_m': 'bAccuracy_mean',
        'f1_m': 'f1_mean',
        'time_m': 'time_mean',
        'label_cost_m': 'label_cost_mean',
        'random_num_m': 'random_num_mean',
        'predict_uncert_num_m': 'predict_uncert_num_mean'
    }

    param_combination_name = "_".join(str(val) for val in list(params.values())[:5])

    if os.path.exists(result_merge_metric):
        workbook = openpyxl.load_workbook(result_merge_metric)
    else:
        workbook = openpyxl.Workbook()
        if 'Sheet' in workbook.sheetnames:
            del workbook['Sheet']

    for sheet_name, metric_key in metric_mapping.items():
        if sheet_name not in workbook.sheetnames:
            sheet = workbook.create_sheet(sheet_name)
            sheet.cell(row=1, column=1).value = 'dataset'
            is_new_sheet = True
        else:
            sheet = workbook[sheet_name]
            is_new_sheet = False

        col_num = 2

        if data_index == 0:
            sheet.cell(row=1, column=col_num).value = param_combination_name

        row_num = data_index + 2

        if is_new_sheet or sheet.cell(row=row_num, column=1).value is None:
            sheet.cell(row=row_num, column=1).value = data_name

        metric_value = results_dict[metric_key]
        sheet.cell(row=row_num, column=col_num).value = metric_value

    workbook.save(result_merge_metric)
    print(f"Mean metrics saved to: {result_merge_metric}")