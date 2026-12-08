from itertools import product

def config_CMIL():
    params_list = {'budget': [0.2],
                 'init_instance': [20],
                 'random_thres': [0.2],
                 'uncertain_step': [0.01],
                 'uncertain_step_max': [0.1],
                 'margin_thres': [0.5],
                   'win_label': [1000],
                   'alpha': [15],
                   'max_w': [50.0],
                   'mi_update_interval': [50]
                   }
    return params_list

def create_param_combination_CMIL(model_params):
    keys = ['budget', 'init_instance', 'random_thres',
            'uncertain_step', 'uncertain_step_max', 'margin_thres', 'mi_update_interval',
            'win_label','alpha','max_w']

    param_combination = [
        dict(zip(keys, values))
        for values in product(*(model_params[k] for k in keys))
    ]
    return param_combination