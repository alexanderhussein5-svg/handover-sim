from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def get_models():
    """Fresh, unfitted estimators. 'boosting' is a PC-side upper bound, not an ESP32 candidate."""
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=0),
        "boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
    }
