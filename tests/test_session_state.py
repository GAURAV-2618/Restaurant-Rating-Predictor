from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pytest
from conftest import extract_functions

@pytest.fixture
def helpers():
    return extract_functions((Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf8'),
        ['prediction_snapshot','initialize_prediction_state','save_prediction','prediction_inputs_changed','clear_prediction'],
        dict(np=np, datetime=datetime, timezone=timezone))

@pytest.fixture
def inputs(helpers):
    return helpers['prediction_snapshot'](500, 50, 2, 1, 'Delhi', ['Indian','Chinese'], 'No','Yes','Random Forest')

@pytest.fixture
def saved(helpers, inputs):
    state={}
    helpers['initialize_prediction_state'](state,'hash1')
    helpers['save_prediction'](state,inputs,'hash1',4.2,1.0,28.0,77.0,['warning'])
    return state

def test_initial(helpers):
    state={}
    assert not helpers['initialize_prediction_state'](state,'hash1')
    assert state['prediction_result'] is None

def test_saved(saved,inputs):
    r=saved['prediction_result']
    assert r['prediction']==4.2 and r['inputs']==inputs and r['warnings']==['warning']
    assert datetime.fromisoformat(r['predicted_at']).tzinfo is not None

def test_rerun_and_navigation(helpers,saved):
    old=saved['prediction_result']
    for _ in range(3):
        assert not helpers['initialize_prediction_state'](saved,'hash1')
        assert saved['prediction_result'] is old

@pytest.mark.parametrize('key,value',[('average_cost',600),('model_name','XGBoost'),('city','Mumbai'),('votes',51)])
def test_changed(helpers,saved,inputs,key,value):
    assert helpers['prediction_inputs_changed'](saved['prediction_result'],dict(inputs,**{key:value}))

def test_cuisine_order(helpers,saved):
    other=helpers['prediction_snapshot'](500,50,2,1,'Delhi',['Chinese','Indian'],'No','Yes','Random Forest')
    assert not helpers['prediction_inputs_changed'](saved['prediction_result'],other)

@pytest.mark.parametrize('rating',[np.nan,np.inf,-1,6])
def test_failed_save_preserves(helpers,saved,inputs,rating):
    old=saved['prediction_result']
    with pytest.raises(ValueError):
        helpers['save_prediction'](saved,inputs,'hash1',rating,1,28,77,[])
    assert saved['prediction_result'] is old

def test_replacement(helpers,saved,inputs):
    helpers['save_prediction'](saved,inputs,'hash1',3.2,1,28,77,[])
    assert saved['prediction_result']['prediction']==3.2

def test_clear(helpers,saved):
    helpers['clear_prediction'](saved)
    assert saved['prediction_result'] is None

def test_artifact_change(helpers,saved):
    assert helpers['initialize_prediction_state'](saved,'hash2')
    assert saved['prediction_result'] is None

def test_snapshot_isolated(helpers,saved,inputs):
    inputs['votes']=999
    assert saved['prediction_result']['inputs']['votes']==50
