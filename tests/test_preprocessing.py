import numpy as np
import pytest
import model_utils as m

def test_columns(raw):
    m.validate_columns(raw)

def test_missing(raw):
    with pytest.raises(ValueError): m.preprocess_data(raw.drop(columns=['Votes']))

def test_rated(data):
    assert (data[m.TARGET_COL]>0).all()

def test_placeholders(raw):
    row=raw.loc[raw[m.TARGET_COL]>0].head(1).copy()
    row.loc[:,['Latitude','Average Cost for two']]=0
    result=m.preprocess_data(row)
    assert result[['Latitude','Longitude','Average Cost for two']].isna().all().all()

def test_cuisine_count(raw):
    row=raw.loc[raw[m.TARGET_COL]>0].head(1).copy()
    row['Cuisines']='Indian, Chinese'
    assert m.preprocess_data(row)['Number of Cuisines'].iloc[0]==2

def test_features(xy):
    X,y=xy
    assert list(X)==m.FEATURE_COLS and X.index.equals(y.index)
    assert m.TARGET_COL not in X

def test_weights(xy):
    w=m.calculate_country_weights(xy[0]); assert np.isfinite(w).all() and (w>0).all()
    assert w.mean()==pytest.approx(1)
