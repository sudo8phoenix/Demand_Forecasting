import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor
from model_wrapper import continue_fitted_estimator

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

def create_mock_data():
    X = pd.DataFrame({"feature1": [1.0, 2.0, 3.0, 4.0], "feature2": [4.0, 3.0, 2.0, 1.0]})
    y = pd.Series([1.5, 2.5, 3.5, 4.5])
    new_X = pd.DataFrame({"feature1": [5.0, 6.0], "feature2": [0.0, -1.0]})
    new_y = pd.Series([5.5, 6.5])
    return X, y, new_X, new_y

def test_pipeline_continuation_warm_start():
    X, y, new_X, new_y = create_mock_data()
    preprocessor = StandardScaler()
    model = RandomForestRegressor(n_estimators=2, warm_start=True, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    
    pipeline.fit(X, y)
    initial_estimators = len(pipeline.named_steps["model"].estimators_)
    
    continued_pipeline, mode = continue_fitted_estimator(pipeline, new_X, new_y)
    
    assert "warm_start" in mode
    assert continued_pipeline is pipeline
    assert len(continued_pipeline.named_steps["model"].estimators_) > initial_estimators
    assert isinstance(continued_pipeline.named_steps["preprocessor"], StandardScaler)

def test_pipeline_continuation_partial_fit():
    X, y, new_X, new_y = create_mock_data()
    preprocessor = StandardScaler()
    model = SGDRegressor(random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    
    pipeline.fit(X, y)
    # SGDRegressor coefficients before continuation
    coef_before = pipeline.named_steps["model"].coef_.copy()
    
    continued_pipeline, mode = continue_fitted_estimator(pipeline, new_X, new_y)
    
    assert mode == "partial_fit"
    assert continued_pipeline is pipeline
    # Ensure coefficients changed slightly after partial_fit
    assert not np.allclose(coef_before, continued_pipeline.named_steps["model"].coef_)
    assert isinstance(continued_pipeline.named_steps["preprocessor"], StandardScaler)

def test_pipeline_continuation_lightgbm():
    if not HAS_LGBM:
        return
    X, y, new_X, new_y = create_mock_data()
    preprocessor = StandardScaler()
    model = lgb.LGBMRegressor(n_estimators=2, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    
    pipeline.fit(X, y)
    assert hasattr(pipeline.named_steps["model"], "booster_")
    
    continued_pipeline, mode = continue_fitted_estimator(pipeline, new_X, new_y)
    
    assert mode == "init_model=booster_"
    assert continued_pipeline is pipeline
    assert isinstance(continued_pipeline.named_steps["preprocessor"], StandardScaler)

class MockXGBRegressor:
    """Mock XGBoost model to test the XGBoost branch of continue_fitted_estimator"""
    def __init__(self):
        self._is_fitted = False
    
    def fit(self, X, y, xgb_model=None):
        self._is_fitted = True
        self.used_xgb_model = xgb_model
        return self

    def get_booster(self):
        return "mock_booster"

def test_pipeline_continuation_xgboost():
    X, y, new_X, new_y = create_mock_data()
    preprocessor = StandardScaler()
    model = MockXGBRegressor()
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    
    # We must mock the fit signature because continue_fitted_estimator inspects it
    import inspect
    def mock_fit(X, y, xgb_model=None):
        pass
    pipeline.named_steps["model"].fit.__func__.__signature__ = inspect.signature(mock_fit)
    
    pipeline.fit(X, y)
    
    continued_pipeline, mode = continue_fitted_estimator(pipeline, new_X, new_y)
    
    assert mode == "xgb_model=get_booster()"
    assert continued_pipeline is pipeline
    assert continued_pipeline.named_steps["model"].used_xgb_model == "mock_booster"
    assert isinstance(continued_pipeline.named_steps["preprocessor"], StandardScaler)

if __name__ == "__main__":
    test_pipeline_continuation_warm_start()
    test_pipeline_continuation_partial_fit()
    test_pipeline_continuation_lightgbm()
    test_pipeline_continuation_xgboost()
    print("All pipeline continuation branch tests passed successfully!")
