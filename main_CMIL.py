import argparse
from pathlib import Path
import openpyxl

from CMIL.run_CMIL import run_CMIL
from CMIL.utils import config_params_CMIL, data_load, utils_outputParam_CMIL
from CMIL.utils.utils import random_perm_n


DATA_TYPE = "binary" # "binary", "multi", "syn"
RATIO = 0.50
N_REPEATS = 10
N_RUNS = 1

DATASETS = {
    "binary": (
        "internet_ads", "SPAM", "WEATHER", "magic04", "covtype", "nomao",
        "adult", "Elec", "PAKDD", "creditcard", "census", "hepatitis",
    ),
    "multi": (
        "thyroid", "GAS", "shuttle", "connect-4",
        "OLYMPIC", "covtype", "lymph", "zoo",
    ),
    "syn": (
        'static_RandomRBF', 'static_RandomTree', 'dynamic_RandomRBF','dynamic_RandomTree'
    ),
}

PARAM_KEYS = (
    "uncertain_step", "uncertain_step_max", "margin_thres", "win_label",
    "alpha", "max_w", "mi_update_interval",
)
METRIC_KEYS = (
    "bAccuracy", "F1", "Time", "label_cost", "random", "predict_uncertain",
)
RAW_HEADERS = (
    "bAccuracy", "F1", "Time", "Label_cost", "random", "predict_uncert",
)
SUMMARY_HEADERS = (
    "dataset", *PARAM_KEYS,
    "bAcc_m", "bAcc_s", "f1_m", "f1_s", "time_m", "time_s",
    "label_cost_m", "label_cost_s", "random_num_m", "random_num_s",
    "predict_uncert_num_m", "predict_uncert_num_s",
)


def load_dataset(data_name):
    if DATA_TYPE == "syn":
        loader = data_load.data_load_imbalance_multi_syn
    elif DATA_TYPE == "multi":
        loader = data_load.data_load_imbalance_multi
    elif data_name in {"covtype", "magic04"}:
        loader = data_load.data_load_imbalance_binary_other
    else:
        loader = data_load.data_load_imbalance_binary

    return loader(data_name, ratio=RATIO)


def open_sheet(path, sheet_name, headers):
    if path.exists():
        workbook = openpyxl.load_workbook(path)
        if sheet_name in workbook.sheetnames:
            return workbook, workbook[sheet_name]
        sheet = workbook.create_sheet(sheet_name)
    else:
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = sheet_name

    sheet.append(headers)
    return workbook, sheet


def write_row(sheet, row_number, values):
    for column, value in enumerate(values, start=1):
        sheet.cell(row=row_number, column=column).value = value


def save_summary(path, sheet_name, row_number, values):
    workbook, sheet = open_sheet(path, sheet_name, SUMMARY_HEADERS)
    try:
        write_row(sheet, row_number, values)
        workbook.save(path)
    finally:
        workbook.close()


def run_dataset(data_name, params, sheet_name, output_path):
    X, Y, X_haphazard, mask = load_dataset(data_name)
    is_synthetic = DATA_TYPE == "syn"

    if is_synthetic:
        headers = (*RAW_HEADERS, "feature_seed")
    else:
        headers = RAW_HEADERS
        permutations = random_perm_n(X.shape[0])

    workbook, sheet = open_sheet(output_path, sheet_name, headers)
    records = []

    try:
        if is_synthetic:
            sheet.delete_rows(1, sheet.max_row)
            sheet.append(headers)

        for run_number in range(1, N_REPEATS + 1):
            if is_synthetic:
                feature_seed = run_number
                print(f"Run {run_number}/{N_REPEATS}, feature seed: {feature_seed}")

                if feature_seed == 1:
                    X_run = X_haphazard.copy()
                    mask_run = mask.copy()
                else:
                    X_run, mask_run = data_load.capricious(
                        X, ratio=RATIO, seed=feature_seed
                    )

                inputs = (X.copy(), Y.copy(), X_run, mask_run)
            else:
                print(f"Permutation {run_number}/{N_REPEATS}")
                perm = permutations[run_number - 1]
                inputs = (X[perm], Y[perm], X_haphazard[perm], mask[perm])

            evaluations, _ = run_CMIL(*inputs, N_RUNS, params)
            metrics = tuple(evaluations[0][key] for key in METRIC_KEYS)
            records.append(metrics)

            row = [float(value) for value in metrics]
            if is_synthetic:
                row.append(feature_seed)

            write_row(sheet, run_number + 1, row)
            workbook.save(output_path)
    finally:
        workbook.close()

    metric_columns = [list(column) for column in zip(*records)]
    return utils_outputParam_CMIL.calculate_mean_std_results(*metric_columns)


def main():
    parser = argparse.ArgumentParser(description="Run the CMIL parameter sweep.")
    parser.parse_args()

    datasets = DATASETS[DATA_TYPE]
    params_list = config_params_CMIL.create_param_combination_CMIL(
        config_params_CMIL.config_CMIL()
    )

    output_dir = Path(__file__).resolve().parent / "Results" / f"{DATA_TYPE}_{RATIO:.2f}"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_summary = output_dir / "0 result_merge_dataset.xlsx"
    param_summary = output_dir / "0 result_merge_param.xlsx"
    metric_summary = output_dir / "0 result_merge_metric.xlsx"

    for param_index, params in enumerate(params_list):
        print(f"\nParameter combination {param_index + 1}/{len(params_list)}: {params}")
        param_values = tuple(params[key] for key in PARAM_KEYS)
        sheet_name = "_".join(map(str, param_values))

        for data_index, data_name in enumerate(datasets):
            print(f"\nDataset {data_index + 1}/{len(datasets)}: {data_name}")
            results, performance = run_dataset(
                data_name, params, sheet_name, output_dir / f"{data_name}.xlsx"
            )

            print(f"Mean balanced accuracy: {results['bAccuracy_mean']}")
            print(f"Mean F1: {results['f1_mean']}")

            utils_outputParam_CMIL.save_mean_metrics_to_sheets(
                str(metric_summary), data_name, data_index, param_index, params, results
            )

            summary_row = (data_name, *param_values, *performance)
            # Keep the latest parameter combination on row 2 of each dataset sheet.
            save_summary(dataset_summary, data_name, 2, summary_row)
            save_summary(param_summary, sheet_name, data_index + 2, summary_row)

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()