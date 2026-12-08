from CMIL.CMIL_Learner import Learner
from CMIL.CMIL_Query import query
import numpy as np

class CMIL():
    def __init__(self, D, all_classes, num_y,
                 budget: float = 0.1,
                 init_instance: int = 50,
                 random_thres: float = 0.1,
                 uncertain_step: float = 0.01,
                 uncertain_step_max: float = 0.1,
                 margin_thres: float = 0.5,
                 ord_indices=None,
                 alpha=15, max_w=50.0, win_label = 1500,
                 mi_update_interval: int = 50
                 ):
        self.classifier = Learner(D, all_classes, epsilon = np.inf, priors = True,
                                  alpha=alpha, max_w=max_w, ord_indices=ord_indices,
                                  mi_update_interval=mi_update_interval)
        self.query = query(budget, init_instance, random_thres,
                           uncertain_step, num_y,
                           uncertain_step_max=uncertain_step_max,
                           margin_thres=margin_thres,win_label=win_label)

    def handleInstance(self, x, y):
        y_pred, pred_proba = self.classifier.predict(x)

        label = self.query.sample(x, pred_proba, y)
        if label:
            predict_prob = np.array(pred_proba)
            if y not in self.query.class_imb_ratio:
                sample_weight = 1.0
            else:
                sample_weight = self.classifier.cal_sample_weight(predict_prob, y, self.query.class_imb_ratio)
            self.classifier.fit(x, y, sample_weight)

        return y_pred
