import numpy as np
import pytest

@pytest.mark.shap
@pytest.mark.slow
@pytest.mark.parametrize('name',['Linear Regression','Decision Tree','Random Forest','XGBoost'])
def test_shap(name,models,xy,explain):
    X,_=xy; p=models[name]; sample=X.iloc[20:22]
    e,method,error,expected=explain(p,X.iloc[:10],sample)
    assert list(e.feature_names)==list(p.named_steps['preprocessor'].get_feature_names_out())
    assert e.values.shape==(len(sample),len(e.feature_names))
    np.testing.assert_allclose(expected,p.predict(sample))
    np.testing.assert_allclose(np.asarray(e.base_values).reshape(-1)+e.values.sum(axis=1),expected,atol=1e-3,rtol=1e-3)
    assert np.isfinite(error)
