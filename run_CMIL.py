from CMIL.utils.utils import seed_everything
from CMIL.utils.metric_utils import get_all_metrics
from CMIL.CMIL_ import CMIL
from tqdm import tqdm
import numpy as np
import time
from CMIL.utils.utils import get_ord_indices

def run_CMIL(X, Y, X_haphazard, mask, num_runs, params):
    X_masked = np.ones_like(X) * np.nan
    X_masked[mask.astype(bool)] = X[mask.astype(bool)]
    all_ord_indices = get_ord_indices(X_masked)
    num_classes = len(np.unique(Y))

    data = []
    for i in range(0, len(Y)):
        x, x_mask, y = X_haphazard[i], mask[i], Y[i]
        X_dict = []
        d_dict = []
        for j in range(0, len(x)):
            if x_mask[j] == 1:
                X_dict.append(x[j])
            elif x_mask[j] == 0:
                X_dict.append(None)
        d_dict.append(X_dict)
        d_dict.append(float(y[0]))
        data.append(d_dict)

    eval_list = []
    dict_pred = {}

    for j in range(num_runs):
        seed_everything(j)
        Y_pred = []
        acc_all = []
        correct_cnt = 0
        num = 0

        start_time = time.time()

        c = []
        for k, g in data:
            c.append(g)
        model = CMIL(len(data[0][0]), np.unique(Y), num_classes,
                     ord_indices=all_ord_indices,
                     budget=params['budget'], init_instance=params['init_instance'], random_thres=params['random_thres'],
                     uncertain_step=params['uncertain_step'],
                     uncertain_step_max=params['uncertain_step_max'],
                     margin_thres=params['margin_thres'],
                     alpha=params['alpha'], max_w=params['max_w'], win_label=params['win_label'],
                     mi_update_interval=params['mi_update_interval'])
        for r, t in tqdm(zip(data, c)):
            num += 1
            X = r[0]
            y = r[1]
            y_pred = model.handleInstance(X, y)
            if y_pred == y:
                correct_cnt += 1
            acc_t = correct_cnt / num
            acc_all.append(acc_t)

            Y_pred.append(y_pred)

        taken_time = time.time() - start_time

        dict_pred[j] = Y_pred
        metrics = get_all_metrics(Y, np.array(Y_pred).reshape(-1, 1), taken_time)
        metrics["label_cost"] = model.query.true_cost
        metrics["random"] = model.query.random
        metrics["predict_uncertain"] = model.query.predict_uncertain
        eval_list.append(metrics)
        del model

    return eval_list, dict_pred