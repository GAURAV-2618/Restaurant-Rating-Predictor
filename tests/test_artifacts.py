import pytest
import model_utils as m

@pytest.fixture
def bundle(tmp_path):
    dataset=tmp_path/'data.csv'; dataset.write_text('a\n1\n')
    b={k:None for k in ['models','best_model_name','cv_results','test_results','holdout_groups','baseline_mae']}
    b.update(artifact_version=m.ARTIFACT_VERSION,training_metadata={**m.get_training_fingerprints(dataset),'trained_at':'test'})
    return b,dataset

def test_roundtrip(bundle,tmp_path,models,xy):
    b,d=bundle; b['models']=models
    b.update(calibration_residuals={name:[0.5]*20 for name in models}, calibration_rows=20, test_rows=20, coverage_results=None, country_coverage_results=None)
    path=m.save_model_artifact(b,tmp_path/'nested'/'test.joblib'); loaded=m.load_model_artifact(path)
    m.validate_artifact_freshness(loaded,d)
    import numpy as np
    np.testing.assert_allclose(loaded['models']['Linear Regression'].predict(xy[0].head()),models['Linear Regression'].predict(xy[0].head()))

def test_missing(tmp_path):
    with pytest.raises(FileNotFoundError): m.load_model_artifact(tmp_path/'missing')

def test_corrupt(tmp_path):
    import pickle
    p=tmp_path/'bad'; p.write_bytes(b'')
    with pytest.raises((EOFError,pickle.UnpicklingError)): m.load_model_artifact(p)

def test_version(bundle,tmp_path):
    b,d=bundle; b['artifact_version']=-1
    with pytest.raises(ValueError): m.load_model_artifact(m.save_model_artifact(b,tmp_path/'bad'))

def test_missing_key(bundle,tmp_path):
    b,d=bundle; del b['models']
    with pytest.raises(ValueError): m.load_model_artifact(m.save_model_artifact(b,tmp_path/'bad'))

def test_dataset_change(bundle):
    b,d=bundle; d.write_text('changed')
    with pytest.raises(ValueError,match='dataset_sha256'): m.validate_artifact_freshness(b,d)

def test_source_mismatch(bundle):
    b,d=bundle; b['training_metadata']['model_utils_sha256']='wrong'
    with pytest.raises(ValueError,match='model_utils_sha256'): m.validate_artifact_freshness(b,d)

def test_timestamp(bundle):
    b,d=bundle; del b['training_metadata']['trained_at']
    with pytest.raises(ValueError,match='timestamp'): m.validate_artifact_freshness(b,d)
