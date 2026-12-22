import random
import os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, precision_score, recall_score

# The Stage-1 score is the probability that a pair is a recorded interaction, not
# a measure of clinical severity. These bands name that likelihood, and they live
# here because api/app.py and src/explain.py both report them: two copies of the
# same threshold is how one gets recalibrated and the other does not.
#
# The cut-offs are not calibrated against a validation set. On the unseen-drug
# splits the "Safe" band still holds a 32-33% actual positive rate
# (AUDIT_REPORT.md section 7.2), so treat the names as ordering, not as a
# clinical go/no-go.
HIGH_LIKELIHOOD_CUT = 0.7
MODERATE_LIKELIHOOD_CUT = 0.4


def likelihood_band(prob):
    """Map a probability to its (risk_level, severity label, band word).

    Both boundaries are exclusive, so a probability exactly at a cut-off falls
    in the lower band.
    """
    if prob > HIGH_LIKELIHOOD_CUT:
        return "High", "High interaction likelihood", "high"
    if prob > MODERATE_LIKELIHOOD_CUT:
        return "Medium", "Moderate interaction likelihood", "moderate"
    return "Safe", "Low interaction likelihood", "low"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def get_device():
    """The training accelerator, fastest available unless PHARMAGNN_DEVICE says.

    The override exists for the accelerator-parity check: PharmaGNN was trained
    on Apple MPS while the external baselines ran on Tesla T4s, so the same
    training script has to be re-runnable on one shared device to show the
    margin is not an artefact of the hardware.
    """
    try:
        import torch
        forced = os.environ.get("PHARMAGNN_DEVICE", "").strip().lower()
        if forced:
            return torch.device(forced)
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    except ImportError:
        return "cpu"

def calculate_metrics(y_true, y_pred_prob, threshold=0.5):
    y_true = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred_binary = (y_pred_prob >= threshold).astype(int)

    # Fail loud: a degenerate evaluation set (one class) has no defined AUROC.
    # Scoring it 0.5 looks like a valid chance-level result and can select a
    # checkpoint from a broken signal (audit finding).
    if len(np.unique(y_true)) < 2:
        raise ValueError(f"degenerate evaluation set: only one class present (n={len(y_true)})")

    auroc = roc_auc_score(y_true, y_pred_prob)
    auprc = average_precision_score(y_true, y_pred_prob)

    acc = accuracy_score(y_true, y_pred_binary)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)

    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "accuracy": float(acc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall)
    }


