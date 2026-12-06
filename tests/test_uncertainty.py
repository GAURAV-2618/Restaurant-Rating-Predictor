import numpy as np
import pytest
import model_utils as m
from test_models import lightweight
from test_session_state import helpers, inputs

@pytest.fixture(scope='module')
def evaluated(data):
    from unittest.mock import patch
    candidates=m.get_candidate_estimators()
    for estimator in candidates.values():
        if 'n_estimators' in estimator.get_params(): estimator.set_params(n_estimators=5,n_jobs=1)
    with patch.object(m,'get_candidate_estimators',return_value=candidates):
        return m.evaluate_and_fit(data.sample(350,random_state=42))

def test_residuals():
    np.testing.assert_allclose(m.calibration_residuals([1,4],[0,6]),[1,1])

def test_rank():
    assert m.conformal_quantile(np.arange(1,10)/10,.8)==pytest.approx(.8)
    assert m.conformal_quantile([.2],.95)==5

@pytest.mark.parametrize('r',[[],[np.nan],[np.inf],[-1],[6]])
def test_bad_residuals(r):
    with pytest.raises(ValueError): m.conformal_quantile(r,.9)

@pytest.mark.parametrize('level',[0,1,-.1,np.nan])
def test_bad_level(level):
    with pytest.raises(ValueError): m.conformal_quantile([.2],level)

def test_bounds():
    lo,hi=m.prediction_interval([0,2.5,5],[1]*20,.9)
    np.testing.assert_allclose(lo,[0,1.5,4]); np.testing.assert_allclose(hi,[1,3.5,5])

def test_metrics():
    assert m.interval_metrics([1,3],[0,0],[2,2])=={'Empirical coverage':.5,'Mean interval width':2.}

def test_partitions(xy):
    a,b,c,ya,yb,yc=m.split_partitions(*xy)
    assert [len(a),len(b),len(c)]==[210,70,70]
    assert not(set(a.index)&set(b.index) or set(a.index)&set(c.index) or set(b.index)&set(c.index))

@pytest.mark.parametrize('name',['Linear Regression','Decision Tree','Random Forest','XGBoost'])
def test_calibrated_model(evaluated,data,name):
    X,y=m.get_features_target(data.sample(350,random_state=42))
    a,b,c,ya,yb,yc=m.split_partitions(X,y)
    p=evaluated['models'][name]
    np.testing.assert_allclose(evaluated['calibration_residuals'][name],m.calibration_residuals(yb,p.predict(b)))
    for level in m.COVERAGE_LEVELS:
        lo,hi=m.prediction_interval(p.predict(c),evaluated['calibration_residuals'][name],level)
        expected=m.interval_metrics(yc,lo,hi)
        row=evaluated['coverage_results'].query('Model == @name and `Target coverage` == @level').iloc[0]
        for k,v in expected.items(): assert row[k]==pytest.approx(v)
   
    expected=m.CountryCostNormalizer().fit(a).country_medians_
    import pandas as pd
    pd.testing.assert_series_equal(p.named_steps['currency'].country_medians_,expected)

def test_artifact(evaluated,tmp_path):
    path=m.save_model_artifact(evaluated,tmp_path/'model.joblib')
    assert m.load_model_artifact(path)['artifact_version']==8
    bad=dict(evaluated,calibration_residuals={})
    with pytest.raises(ValueError): m.load_model_artifact(m.save_model_artifact(bad,path))

def test_interval_state(helpers,inputs):
    state={}; helpers['initialize_prediction_state'](state,'a')
    intervals={.9:(3.5,4.8)}
    helpers['save_prediction'](state,inputs,'a',4.2,1,28,77,[],intervals)
    intervals[.9]=(0,5)
    helpers['initialize_prediction_state'](state,'a')
    assert state['prediction_result']['intervals'][.9]==(3.5,4.8)
    with pytest.raises(ValueError): helpers['save_prediction'](state,inputs,'a',4.2,1,28,77,[],{.9:(4.5,5)})
    assert state['prediction_result']['intervals'][.9]==(3.5,4.8)
