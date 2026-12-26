from handover.strategies.loss_triggered import LossTriggered
from handover.strategies.event_triggered import EventTriggered
from handover.strategies.ml_predictor import MLPredictor

NAMES = {"A_loss": LossTriggered, "B_event": EventTriggered, "C_ml": MLPredictor}


def make_strategy(name, **params):
    return NAMES[name](**params)
