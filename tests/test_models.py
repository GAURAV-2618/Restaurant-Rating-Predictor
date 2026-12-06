import numpy as np
import pytest
import model_utils as m

@pytest.mark.parametrize('name',['Linear Regression','Decision Tree','Random Forest','XGBoost'])
def test_model(name,models,xy):
    assert name in models, f'{name} unavailable; check requirements'
    X,y=xy; p=models[name]; pred=p.predict(X.iloc[:10]); clipped=m.clip_ratings(pred)
    assert np.isfinite(pred).all() and len(pred)==10
    assert ((clipped>=0)&(clipped<=5)).all()
    assert np.isfinite(m.clipped_mae(p,X,y))
    assert np.isfinite(m.clipped_rmse(p,X,y))
    assert np.isfinite(m.clipped_r2(p,X,y))

def test_clipping():
    np.testing.assert_array_equal(m.clip_ratings([-2,0,2.5,5,7]),[0,0,2.5,5,5])

def test_balanced_mae():
    import pandas as pd
    assert m.country_balanced_mae(pd.DataFrame({'Country Code':[1,1,2]}),[1,1,1],[1,1,3])==pytest.approx(1)

@pytest.fixture
def lightweight(monkeypatch):
    original=m.get_candidate_estimators
    def candidates():
        result=original()
        for estimator in result.values():
            if 'n_estimators' in estimator.get_params(): estimator.set_params(n_estimators=5,n_jobs=1)
        return result
    monkeypatch.setattr(m,'get_candidate_estimators',candidates)

def test_evaluation(data,lightweight):
    result=m.evaluate_and_fit(data.sample(350,random_state=42))
    assert len(result['models'])==4
    assert result['best_model_name']==result['cv_results'].iloc[0]['Model']
    assert np.isfinite(result['test_results']['MAE']).all()

@pytest.mark.parametrize('function,flag',[('compare_country_weighting','Country Weighting'),('compare_feature_engineering','Engineered')])
def test_comparisons(data,lightweight,function,flag):
    result=getattr(m,function)(data.sample(350,random_state=42))
    assert len(result)==8 and set(result[flag])=={True,False}
    assert np.isfinite(result['CV MAE']).all()
