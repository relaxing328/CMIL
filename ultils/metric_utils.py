from sklearn.metrics import (balanced_accuracy_score, f1_score)


# Balanced Accuracy
def BalancedAccuracy(y_actual, y_pred):
    return balanced_accuracy_score(y_actual, y_pred)*100

def F1(y_actual, y_pred):
    return f1_score(y_actual, y_pred, average='macro')*100

def get_all_metrics(Y_true, Y_pred, time_taken):
    balanced_accuracy = BalancedAccuracy(Y_true, Y_pred)
    f1_score = F1(Y_true, Y_pred)

    return {"bAccuracy"     : balanced_accuracy,
            "F1"            : f1_score,
            "Time"          : time_taken}