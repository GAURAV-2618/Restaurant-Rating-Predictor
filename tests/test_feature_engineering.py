import numpy as np
import pandas as pd
import pytest
import model_utils as m

def test_cost():
    train=pd.DataFrame({'Country Code':[1,1,2],'Average Cost for two':[100,300,1000]})
    t=m.CountryCostNormalizer().fit(train)
    test=pd.DataFrame({'Country Code':[1,2,3],'Average Cost for two':[400,500,100]})
    result=t.transform(test)['Relative Cost']
    np.testing.assert_allclose(result,[2,.5,np.nan],equal_nan=True)
    assert t.country_medians_[1]==200

def test_location():
    train=pd.DataFrame({'Country Code':[1,1],'City':['A','A'],'Latitude':[10.,20.],'Longitude':[30.,40.]})
    t=m.CityLocation().fit(train)
    test=pd.DataFrame({'Country Code':[1,9],'City':['B','Z'],'Latitude':[99.,99.],'Longitude':[99.,99.]})
    np.testing.assert_allclose(t.transform(test)[['Latitude','Longitude']],[[15,35],[15,35]])

def test_cuisines():
    t=m.CuisineEncoder().fit(pd.DataFrame({'Cuisines':['Indian, Chinese','Indian']}))
    assert list(t.get_feature_names_out())==['Cuisine_chinese','Cuisine_indian']
    np.testing.assert_array_equal(t.transform(pd.DataFrame({'Cuisines':[' INDIAN, Indian, unknown',None]})).toarray(),[[0,1],[0,0]])

def test_logs():
    X=pd.DataFrame({'Votes':[0,100,-1,np.inf],'Relative Cost':[1,2,-1,np.inf]})
    r=m.RestaurantFeatureEngineer().fit_transform(X)
    np.testing.assert_allclose(r['Log Votes'],[0,np.log1p(100),np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(r['Log Relative Cost'],[np.log(2),np.log(3),np.nan,np.nan],equal_nan=True)
    assert 'Log Votes' not in X

def test_feature_names(models,xy):
    p=models['Linear Regression']; names=p.named_steps['preprocessor'].get_feature_names_out()
    assert len(names)==p[:-1].transform(xy[0]).shape[1]
    assert any('Log Votes' in n for n in names)

def test_baseline(xy):
    from sklearn.linear_model import LinearRegression
    p=m.make_pipeline(LinearRegression(),use_engineered=False).fit(*xy)
    assert not any('Log Votes' in n for n in p.named_steps['preprocessor'].get_feature_names_out())
