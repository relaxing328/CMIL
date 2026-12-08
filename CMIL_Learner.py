from math import log, e, pi
import numpy as np
from collections import defaultdict
import math

class Learner(object):
    def __init__(self, D, all_classes, epsilon=np.inf, priors=False,
                 alpha=15, min_w=1.0, max_w=50.0,
                 mi_decay: float = 0.99,
                 mi_update_interval: int = 50,
                 ord_indices=None,
                 ):

        self.alpha = alpha
        self.min_w = min_w
        self.max_w = max_w

        self.epsilon = epsilon
        self.D_ = np.int32(D)
        assert self.D_ > 0
        self.priors_ = priors

        self.instance_seen = 0
        self.all_classes = all_classes

        self.n_ = {}
        self.mean_ = {}
        self.M2_ = {}
        self.var_ = {}

        self.discrete_counts_ = {}  # {class: {feature_idx: {value: count}}}
        self.discrete_n_ = {}       # {class: numpy_array}

        self.total_ = 0.0
        self.class_counts_ = defaultdict(int)
        self.min_var_ = np.inf

        self.store_weight = []
        self.store_imb_factor = []
        self.store_diff = []
        self.store_margin = []

        self.use_mi_weight = True
        self.mi_decay = mi_decay
        self.mi_update_interval = mi_update_interval
        self.mi_weight_ = np.ones(D, dtype=np.float64)

        self.global_n_ = np.zeros(D, dtype=np.float64)
        self.global_mean_ = np.zeros(D, dtype=np.float64)
        self.global_M2_ = np.zeros(D, dtype=np.float64)
        self.feature_importance_ = np.zeros(D, dtype=np.float64)

        self._sorted_class_idx = sorted(range(len(self.all_classes)), key=lambda k: self.all_classes[k])
        self.ord_set_ = frozenset(ord_indices)
        self.disc_idx_ = np.array(sorted(self.ord_set_), dtype=np.int64)
        self.cont_idx_ = np.array(
            [i for i in range(self.D_) if i not in self.ord_set_],
            dtype=np.int64
        )

        self.n_labeled = 0

    def _get_class_prior(self, y):
        """Get the log prior probability of a class."""
        if self.priors_ and self.total_ > 0 and self.class_counts_[y] > 0:
            return log(self.class_counts_[y] / self.total_)
        else:
            return 0.0

    # ──────────────────────────────────────────────────────
    # ──────────────────────────────────────────────────────
    def predict(self, x):
        """
        Predict the class of a sample.
        x: Feature vector.
        ord_indices: List of discrete feature indices.
        Returns: (predicted class, list of probabilities for all classes).
        """
        assert len(x) == self.D_
        self.instance_seen += 1

        if self.instance_seen == 1:
            default_probs = np.zeros(len(self.all_classes))
            default_probs[0] = 1
            return self.all_classes[0], default_probs

        all_classes = self.all_classes
        mean_dict = self.mean_
        var_dict = self.var_
        n_dict = self.n_
        discrete_counts = self.discrete_counts_
        discrete_n = self.discrete_n_
        mi_weight = self.mi_weight_
        use_mi = self.use_mi_weight
        eps = self.epsilon
        get_class_prior = self._get_class_prior
        D_ = self.D_
        # ord_set = set(ord_indices)
        disc_idx = self.disc_idx_
        cont_idx = self.cont_idx_

        scores = {}

        for y in all_classes:
            score = get_class_prior(y)
            mean_y = mean_dict.get(y)
            var_y = var_dict.get(y) if mean_y is not None else None
            n_y = n_dict.get(y) if mean_y is not None else None
            disc_counts_y = discrete_counts.get(y)
            disc_n_y = discrete_n.get(y) if disc_counts_y is not None else None

            y_has_stats = mean_y is not None

            for i in disc_idx:
                xi = x[i]
                if xi is None or np.isnan(xi):
                    continue

                if use_mi:
                    w_mi = mi_weight[i]
                else:
                    w_mi = 1.0

                if disc_counts_y is not None and i in disc_counts_y:
                    counts_i = disc_counts_y[i]
                    total_count = disc_n_y[i]
                    if total_count <= 0:
                        log_p = log(eps) if eps != np.inf else -1e9
                    else:
                        value_count = counts_i[xi]
                        k = len(counts_i)
                        if k == 0:
                            k = 1
                        smoothed_prob = (value_count + 1.0) / (total_count + k)
                        log_p = log(max(smoothed_prob, 1e-10))
                else:
                    log_p = log(eps) if eps != np.inf else -1e9

                score += w_mi * log_p

            for i in cont_idx:
                xi = x[i]
                if xi is None or np.isnan(xi):
                    continue

                if use_mi:
                    w_mi = mi_weight[i]
                else:
                    w_mi = 1.0

                if y_has_stats and n_y[i] > 0:
                    m = mean_y[i]
                    v = var_y[i] + (self.min_var_ / 1000.0 if self.min_var_ != np.inf else 1e-9)
                    log_p = -0.5 * log(2 * pi * v) - ((xi - m) ** 2 / (2 * v))
                else:
                    log_p = log(eps) if eps != np.inf else -1e9

                score += w_mi * log_p

            scores[y] = score

        return self._scores_to_pred(scores)

    def _scores_to_pred(self, scores):
        classes = self.all_classes
        if not scores:
            probs = np.ones(len(classes)) / len(classes)
            prob_list = [float(probs[k]) for k in self._sorted_class_idx]
            return classes[0], prob_list

        score_values = np.array([scores.get(y, -1e9) for y in classes])

        if not np.any(np.isfinite(score_values)):
            probs = np.ones(len(classes)) / len(classes)
            prob_list = [float(probs[k]) for k in self._sorted_class_idx]
            return classes[0], prob_list

        max_score = np.max(score_values[np.isfinite(score_values)])
        diff = score_values - max_score
        diff[~np.isfinite(diff)] = -700

        exp_scores = np.where(diff > -700, np.exp(np.clip(diff, -700, 0)), 0.0)
        total_exp = exp_scores.sum()
        probabilities = exp_scores / total_exp if total_exp > 0 else np.ones(len(classes)) / len(classes)

        prob_list = [float(probabilities[k]) for k in self._sorted_class_idx]
        best_class = classes[np.argmax(probabilities)]

        return best_class, prob_list

    def fit(self, x, y, sample_weight):
        assert len(x) == self.D_
        w = float(sample_weight) if sample_weight is not None else 1.0
        if w <= 0:
            print("w is less than or equal to 0")
            return

        self.total_ += w
        self.class_counts_[y] += w
        # ord_set = set(ord_indices)
        disc_idx = self.disc_idx_
        cont_idx = self.cont_idx_

        if y not in self.n_:
            self._init_class_stats(y, self.disc_idx_)

        n_y = self.n_[y]
        mean_y = self.mean_[y]
        M2_y = self.M2_[y]
        var_y = self.var_[y]
        disc_counts_y = self.discrete_counts_[y]
        disc_n_y = self.discrete_n_[y]
        global_n = self.global_n_
        global_mean = self.global_mean_
        global_M2 = self.global_M2_

        for i in disc_idx:
            xi = x[i]
            if xi is None or np.isnan(xi):
                continue

            counts_i = disc_counts_y[i]
            counts_i[xi] = counts_i.get(xi, 0.0) + w
            disc_n_y[i] += w

        for i in cont_idx:
            xi = x[i]
            if xi is None or np.isnan(xi):
                continue

            n_old = n_y[i]
            n_new = n_old + w
            n_y[i] = n_new
            if n_new > 0:
                mean_old = mean_y[i]
                delta = xi - mean_old
                mean_new = mean_old + (w / n_new) * delta
                mean_y[i] = mean_new
                M2_y[i] += w * delta * (xi - mean_new)
                if n_new > 1e-12:
                    var_y[i] = M2_y[i] / n_new
                    if 0 < var_y[i] < self.min_var_:
                        self.min_var_ = var_y[i]
                else:
                    var_y[i] = 0.0

            n_old_global = global_n[i]
            n_new_global = n_old_global + w
            global_n[i] = n_new_global
            if n_new_global > 0:
                delta_global = xi - global_mean[i]
                global_mean[i] += (w / n_new_global) * delta_global
                global_M2[i] += w * delta_global * (xi - global_mean[i])

        self.n_labeled += 1
        if self.use_mi_weight and self.n_labeled % self.mi_update_interval == 0:
            self._update_feature_importance(disc_idx)
            self._update_mi_weights()

    def _init_class_stats(self, y, disc_idx):
        """Initialize the statistics containers for a class."""
        D = self.D_
        self.n_[y] = np.zeros(D, dtype=np.float64)
        self.mean_[y] = np.zeros(D, dtype=np.float64)
        self.M2_[y] = np.zeros(D, dtype=np.float64)
        self.var_[y] = np.zeros(D, dtype=np.float64)
        self.discrete_counts_[y] = {}
        self.discrete_n_[y] = np.zeros(D, dtype=np.float64)
        for i in disc_idx:
            self.discrete_counts_[y][i] = defaultdict(float)

    # ──────────────────────────────────────────────────────
    # ──────────────────────────────────────────────────────
    def _update_feature_importance(self, ord_set):
        if self.total_ <= 0:
            return
        for i in range(self.D_):
            if i in ord_set:
                self.feature_importance_[i] = self._discrete_feature_importance(i)
            else:
                self.feature_importance_[i] = self._continuous_feature_importance(i)

    def _get_uniform_weights(self, active_classes):
        """Give each active class equal weight (1/K) regardless of sample size to reduce the effect of class imbalance on importance estimates."""
        K = len(active_classes)
        return {y: 1.0 / K for y in active_classes}

    def _continuous_feature_importance(self, i):
        if self.global_n_[i] < 10:
            return 0.0

        active_classes = [y for y in self.all_classes
                          if y in self.n_ and self.n_[y][i] >= 1]
        if not active_classes:
            return 0.0

        p_y = self._get_uniform_weights(active_classes)

        weighted_mean = 0.0
        within_var = 0.0
        for y in active_classes:
            py = p_y[y]
            mean_yi = self.mean_[y][i]
            weighted_mean += py * mean_yi
            within_var += py * self.var_[y][i]

        between_var = 0.0
        for y in active_classes:
            py = p_y[y]
            diff = self.mean_[y][i] - weighted_mean
            between_var += py * diff * diff

        if within_var <= 1e-9:
            return 0.0

        fisher_score = between_var / within_var
        return fisher_score / (1.0 + fisher_score)

    def _discrete_feature_importance(self, i):
        """Compute normalized information gain for discrete features using uniform class weights to reduce the effect of class imbalance."""
        disc_counts = self.discrete_counts_
        disc_n = self.discrete_n_

        active_classes = [y for y in self.all_classes
                          if y in disc_counts and i in disc_counts[y] and disc_n[y][i] > 0]
        if not active_classes:
            return 0.0

        p_y = self._get_uniform_weights(active_classes)

        h_y = 0.0
        for y in active_classes:
            py = p_y[y]
            if py > 0:
                h_y -= py * math.log(py + 1e-12)

        if h_y <= 1e-12:
            return 0.0

        all_values = set()
        for y in active_classes:
            all_values.update(disc_counts[y][i].keys())

        if not all_values:
            return 0.0

        num_values = len(all_values)
        h_y_given_x = 0.0

        for v in all_values:
            pv_given_y = {}
            for y in active_classes:
                total_count_y = disc_n[y][i]
                c_yv = disc_counts[y][i].get(v, 0)
                pv_given_y[y] = (c_yv + 1.0) / (total_count_y + num_values)

            p_v = 0.0
            for y in active_classes:
                p_v += p_y[y] * pv_given_y[y]

            if p_v <= 0:
                continue

            h_cond = 0.0
            for y in active_classes:
                p_y_given_v = (p_y[y] * pv_given_y[y]) / p_v
                if p_y_given_v > 0:
                    h_cond -= p_y_given_v * math.log(p_y_given_v + 1e-12)

            h_y_given_x += p_v * h_cond

        return max(0.0, h_y - h_y_given_x) / (h_y + 1e-12)

    def _update_mi_weights(self):
        """Map feature importance to MI weights in [1.0, 2.0] using vectorized operations."""
        if not self.use_mi_weight:
            return

        fi = self.feature_importance_
        fi_min, fi_max = fi.min(), fi.max()
        fi_range = fi_max - fi_min
        if fi_range > 1e-8:
            self.mi_weight_ = 1.0 + (fi - fi_min) / fi_range
        else:
            self.mi_weight_ = np.ones(self.D_)


    def cal_sample_weight(self, prob, y, class_imb_ratio):
        if self.instance_seen == 1:
            return 1

        true_label = int(y)
        pred_probs = [min(1.0, max(0.0, p)) for p in prob]

        max1, max2, idx1, idx2 = -1, -1, -1, -1
        for i, p in enumerate(pred_probs):
            if p > max1:
                max2, idx2 = max1, idx1
                max1, idx1 = p, i
            elif p > max2:
                max2, idx2 = p, i

        y_c1 = idx1
        y_c2 = idx2 if idx2 != -1 else idx1
        margin = max1 - max2

        if y_c1 == true_label:
            tf = 1
            s = 0
        elif y_c2 == true_label:
            tf = -1
            s = 1
        else:
            tf = -1
            s = 0

        diff = (1 - tf * margin) * math.exp(1 - tf - s)

        imb_factor = math.log1p(1 / class_imb_ratio[true_label])

        imb_logs = [
            math.log1p(1 / r)
            for r in class_imb_ratio.values()
            if r > 0
        ]
        max_imb_log = max(imb_logs) if imb_logs else 1.0
        imb_log = math.log1p(1 / class_imb_ratio[true_label])
        imb_factor_norm = imb_log / max_imb_log
        final_weight = diff * (1 + self.alpha * imb_factor_norm)

        final_weight = max(self.min_w, min(self.max_w, final_weight))

        return final_weight