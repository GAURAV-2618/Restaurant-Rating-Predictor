import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import model_utils as m

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(scope='session')
def raw():
    return pd.read_csv(ROOT / 'Dataset.csv', encoding='utf-8-sig')

@pytest.fixture(scope='session')
def data(raw):
    return m.preprocess_data(raw)

@pytest.fixture(scope='session')
def xy(data):
    return m.get_features_target(data.sample(n=min(350,len(data)), random_state=42))

@pytest.fixture(scope='session')
def models(xy):
    X,y=xy
    result={}
    for name, estimator in m.get_candidate_estimators().items():
        if 'n_estimators' in estimator.get_params():
            estimator.set_params(n_estimators=5,n_jobs=1)
        result[name]=m.make_pipeline(estimator).fit(X,y)
    return result

def extract_functions(source, names, namespace):
    
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    for node in nodes:
        node.decorator_list = []  
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<project functions>','exec'),namespace)
    return namespace

@pytest.fixture(scope='session')
def validator():
    return extract_functions((ROOT/'app.py').read_text(encoding='utf8'), ['get_unique_cuisines','validate_prediction_inputs'], {'np':np,'pd':pd})['validate_prediction_inputs']

@pytest.fixture(scope='session')
def explain():
    shap=pytest.importorskip('shap')
    nb=json.loads((ROOT/'restaurant_predict.ipynb').read_text(encoding='utf8'))
    source=next(''.join(c['source']) for c in nb['cells'] if 'def explain_pipeline(' in ''.join(c['source']))
    return extract_functions(source,['explain_pipeline'],{'np':np,'pd':pd,'shap':shap,'RANDOM_STATE':42})['explain_pipeline']
