def test_package_imports():
    import walk_forward_forecasting
    assert walk_forward_forecasting is not None

def test_libraries_import():
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn
    import statsmodels
    import torch
    assert torch.__version__
