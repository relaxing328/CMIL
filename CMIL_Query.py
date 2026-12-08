import numpy as np
import random

class BaseQuery:
    def __init__(self,
                 budget: float = 0.1,
                 init_instance: int = 50,
                 random_thres: float = 0.1,
                 random_seed: int = 42):
        """
        Args:
            budget: Overall labeling budget.
            init_instance: Number of warm-up instances.
            random_thres: Random sampling threshold.
            random_seed: Random seed.
        """
        self.init_instance = init_instance
        self.random_thres = random_thres

        self.budget = budget
        self.labeling_cost = 0
        self.instances_seen = 0
        self.cost = 0
        self.labeled_instances = []

        self.random = 0
        self.predict_uncertain = 0
        self.selective = 0


        if random_seed > 0:
            random.seed(random_seed)
            np.random.seed(random_seed)
            self.classifier_random = random.Random(random_seed)
        else:
            self.classifier_random = random.Random()

    def random_sample(self):
        label = False
        r = self.classifier_random.random()
        if r < self.budget:
            label = True
        return label

    def update_cost(self):
        self.cost = (self.labeling_cost +1) / self.instances_seen if self.instances_seen > 0 else 0
        return self.cost

    def update_labelInstance(self):
        self.labeled_instances.append(self.instances_seen)


def _clip_margin_thres(value):
    """Clip the margin threshold to [0, 1]."""
    return float(np.clip(value, 0.0, 1.0))


def uncertainty_sample(q, predict):
    label = False
    predict = np.array(predict, dtype=float)

    first_max_idx = int(np.argmax(predict))
    predict_copy = predict.copy()
    predict_copy[first_max_idx] = -1.0
    second_max_idx = int(np.argmax(predict_copy)) if len(predict) > 1 else (1 - first_max_idx)

    q.first_max_idx = first_max_idx
    q.second_max_idx = second_max_idx

    margin = predict[first_max_idx] - predict[second_max_idx]
    thres = q.mutualMarginThres[first_max_idx][second_max_idx]

    if margin < thres:
        label = True
        q.is_uncertain = True
        q.predict_uncertain += 1

    return label


def query_mine(q, x, predict, true_label):
    q.instances_seen += 1
    q.is_uncertain = False
    q.is_selective = False
    label = False
    label_random = False

    predict = np.array(predict)
    predict_idx = np.argmax(predict)

    if q.instances_seen <= q.init_instance:
        label = True
        q.update_label_window(true_label)
        q._update_class_imb_ratio()
    else:
        q.update_cost()
        if q.cost <= q.budget:
            label_random = q.random_sample()
            if label_random:
                q.random += 1
                label = True

            label_uncertain = uncertainty_sample(q, predict)
            if label_uncertain:
                label = True

    if label:
        q.labeling_cost += 1
    q.true_cost = q.labeling_cost / q.instances_seen if q.instances_seen > 0 else 0

    if q.instances_seen > q.init_instance:
        if label_random:
            q.update_label_window(true_label)
        else:
            q.update_label_window(-1)
        q._update_class_imb_ratio()

        i = q.first_max_idx
        j = q.second_max_idx
        imb_true = q.class_imb_ratio.get(true_label, 1.0)

        if q.is_uncertain and true_label == i:


            decay = min(q.uncertain_step * imb_true, q.uncertain_step_max)
            q.mutualMarginThres[i][j] = q.mutualMarginThres[i][j] * (1.0 - decay)
        elif label and not q.is_uncertain and true_label == j:

            eps = 1e-3
            boost = q.uncertain_step / max(imb_true, eps)
            boost = min(boost, q.uncertain_step_max)
            q.mutualMarginThres[i][j] = max(
                q.margin_thres,
                _clip_margin_thres(q.mutualMarginThres[i][j] * (1.0 + boost))
            )

    return label


class query(BaseQuery):
    def __init__(self,
                 budget: float = 0.1,
                 init_instance: int = 50,
                 random_thres: float = 0.1,
                 uncertain_step: float = 0.01,
                 number_of_classes: int = 2,
                 win_label: int = 1500,
                 random_seed: int = 42,
                 margin_thres: float = 0.5,
                 uncertain_step_max: float = 0.1):
        super().__init__(budget, init_instance, random_thres, random_seed)
        n = number_of_classes
        self.number_of_classes = n


        self.uncertain_step = uncertain_step
        self.uncertain_step_max = uncertain_step_max
        self.is_uncertain = False
        self.is_selective = False
        self.true_cost = 0

        self.margin_thres = margin_thres
        self.mutualMarginThres = [[margin_thres] * n for _ in range(n)]
        self.first_max_idx = 0
        self.second_max_idx = 1


        self.win_label_size = win_label
        self.true_label_win = [-2] * win_label
        self.pos_window = 0
        self.window_counts = {}
        self.qty_nans = 0
        self.class_imb_ratio = {}

    def update_label_window(self, true_label):
        """Update the sliding window used to track randomly sampled labels."""

        old = self.true_label_win[self.pos_window]
        if old != -2:
            self.window_counts[old] -= 1
            if self.window_counts[old] == 0:
                del self.window_counts[old]
        if old == -1:
            self.qty_nans -= 1


        if true_label != -2:
            self.window_counts[true_label] = self.window_counts.get(true_label, 0) + 1
        if true_label == -1:
            self.qty_nans += 1

        self.true_label_win[self.pos_window] = true_label
        self.pos_window = (self.pos_window + 1) % self.win_label_size

    def _update_class_imb_ratio(self):
        sum_labels = sum(self.window_counts.values())
        denom = sum_labels - self.qty_nans

        if denom == 0:
            return

        observed_classes = [cls for cls in self.window_counts.keys() if cls != -1]
        num_observed_classes = len(observed_classes)

        for cls in observed_classes:
            cnt = self.window_counts.get(cls, 0)
            self.class_imb_ratio[cls] = cnt * num_observed_classes / denom

    def sample(self, x, predict, true_label):
        return query_mine(self, x, predict, true_label)