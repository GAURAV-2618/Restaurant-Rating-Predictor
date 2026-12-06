import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def inputs():
    df=pd.DataFrame({'Country Code':[1]*25,'City':['A']*25,'Cuisines':['Indian, Chinese']*25,'Average Cost for two':[100]*25,'Votes':[20]*25,'Number of Cuisines':[2]*25})
    return dict(average_cost=100,votes=20,price_range=2,country_code=1,city='A',selected_cuisines=['Indian'],table_booking='Yes',online_delivery='No',model_name='Linear Regression',df=df,models={'Linear Regression':None},min_votes=4)

def test_valid(validator,inputs):
    assert validator(**inputs)==([],[])

@pytest.mark.parametrize('field,value',[('average_cost',-1),('average_cost',0),('average_cost',np.nan),('average_cost',np.inf),('average_cost','100'),('average_cost',True),('votes',0),('votes',4.5),('votes',np.inf),('votes',np.nan),('price_range',5),('country_code',999),('city','B'),('selected_cuisines',[]),('selected_cuisines',['Indian','Indian']),('selected_cuisines',['Unknown']),('selected_cuisines',[None]),('table_booking','Maybe'),('online_delivery','Maybe'),('model_name','Unknown')])
def test_invalid(validator,inputs,field,value):
    inputs[field]=value
    errors,warnings=validator(**inputs); assert errors and not warnings

@pytest.mark.parametrize('field,value,word',[('average_cost',10000,'high'),('average_cost',1,'low'),('votes',10000,'high')])
def test_warning(validator,inputs,field,value,word):
    inputs[field]=value; errors,warnings=validator(**inputs)
    assert not errors and any(word in w for w in warnings)
