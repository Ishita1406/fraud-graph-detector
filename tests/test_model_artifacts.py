import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.model import load_model
from fraud_graph.predict import predict_transaction

MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"
PROFILE_PATH = config.PROJECT_ROOT / "models" / "graph_profile.pkl"

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and PROFILE_PATH.exists()), reason="trained model not present"
)


@pytest.fixture(scope="module")
def model_and_profile():
    model = load_model(MODEL_PATH)
    with open(PROFILE_PATH, "rb") as f:
        profile = pickle.load(f)
    return model, profile


def test_fraud_like_transaction_scores_higher_than_legit_like(model_and_profile) -> None:
    model, profile = model_and_profile

    fraud_like = {
        "step": 700,
        "transaction_type": "TRANSFER",
        "amount": 181000.0,
        "name_orig": "C_TEST_FRAUD_ORIG",
        "old_balance_orig": 181000.0,
        "new_balance_orig": 0.0,
        "name_dest": "C_TEST_FRAUD_DEST",
        "old_balance_dest": 0.0,
        "new_balance_dest": 181000.0,
    }
    legit_like = {
        "step": 700,
        "transaction_type": "PAYMENT",
        "amount": 50.0,
        "name_orig": "C_TEST_LEGIT_ORIG",
        "old_balance_orig": 5000.0,
        "new_balance_orig": 4950.0,
        "name_dest": "M_TEST_LEGIT_DEST",
        "old_balance_dest": 0.0,
        "new_balance_dest": 0.0,
    }

    fraud_result = predict_transaction(fraud_like, model, profile)
    legit_result = predict_transaction(legit_like, model, profile)

    assert fraud_result.fraud_probability > legit_result.fraud_probability
    assert legit_result.risk_category == "LOW"
