import numpy as np
from patchtda import generate_point_cloud, compute_ph

def test_generate_point_cloud():
    data = np.random.rand(9, 9, 9)
    points = generate_point_cloud(data)
    assert isinstance(points, np.ndarray)

def test_compute_ph():
    points = np.random.rand(27, 3)
    dgms = compute_ph(points)
    assert isinstance(dgms, list)
    assert all(isinstance(x, np.ndarray) for x in dgms)
    assert all(x.ndim == 2 for x in dgms)  # Each diagram should be 2D array
    assert all(x.shape[1] == 2 for x in dgms)  # Each point should have birth/death time

def test_compute_ph_alpha_complex():
    points = np.random.rand(27, 2)
    dgms = compute_ph(points, filtration_method='alpha')
    assert all(x.ndim == 2 for x in dgms)  # Each diagram should be 2D array
    assert all(x.shape[1] == 2 for x in dgms)  # Each point should have birth/death time

def test_compute_ph_rips_complex():
    points = np.random.rand(27, 2)
    dgms = compute_ph(points, filtration_method='rips')
    assert all(x.ndim == 2 for x in dgms)  # Each diagram should be 2D array
    assert all(x.shape[1] == 2 for x in dgms)  # Each point should have birth/death time