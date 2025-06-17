import numpy as np
from gudhi import RipsComplex, AlphaComplex
from typing import get_args
from .parameters import FiltrationMethod, HomologyDimension

def compute_ph(
    point_cloud: np.ndarray,
    filtration_method: FiltrationMethod = 'alpha',
    max_dimension: HomologyDimension = 2
    ) -> list[np.ndarray]:
    
    """
    This function computes persistent homology using either Alpha or Rips complex filtration methods. It processes
    a point cloud and returns persistence diagrams showing the birth and death times of topological features
    across different dimensions.
    
    Parameters
    ----------
    point_cloud : np.ndarray, shape (n_points, n_dimensions)
        Array containing point cloud coordinates where each row represents a point
        and each column represents a dimension.
    filtration_method : str, default='alpha' 
        Method used to construct the filtration. Must be one of:
        - 'alpha': Uses Alpha complex for filtration
        - 'rips': Uses Vietoris-Rips complex for filtration
    max_dimension : int, default=2
        Maximum homology dimension to compute:
        - 0: Connected components
        - 1: Loops/holes
        - 2: Voids/cavities
    
    Returns
    -------
    list of np.ndarray
        List of persistence diagrams, one for each dimension up to max_dimension.
        Each diagram is a (n_features, 2) array containing birth and death times
        of topological features.
    
    Raises
    ------
    ValueError
        If filtration_method is not one of the supported methods.
    
    Notes
    -----
    The persistence diagrams exclude features with infinite death times.
    For dimension k, the diagram shows when k-dimensional holes appear and disappear
    during the filtration process.
    
    Examples
    --------
    >>> points = np.array([[0,0], [1,0], [0,1], [1,1]])
    >>> diagrams = compute_ph(points, 'alpha', 1)
    >>> print(len(diagrams))  # Returns 2 diagrams (dim 0 and 1)
    2
    point_cloud: np.ndarray,
    filtration_method: FiltrationMethod = 'alpha',
    max_dimension: HomologyDimension = 2
    ) -> np.ndarray:
    
    """
    
    if filtration_method not in get_args(FiltrationMethod):
        raise ValueError(f"Unsupported filtration method '{filtration_method}'. Available filtration methods: {get_args(FiltrationMethod)}")
    
    dgms = []
    
    if filtration_method == 'alpha':
        filtration = AlphaComplex(points=point_cloud).create_simplex_tree()
    elif filtration_method == 'rips':
        filtration = RipsComplex(points=point_cloud).create_simplex_tree()
    
    filtration.persistence()

    for i in range(max_dimension + 1):  
        ph_temp = filtration.persistence_intervals_in_dimension(i)
        ph_temp = ph_temp[~np.isinf(ph_temp).any(axis=1),:]
        dgms.append(ph_temp)
    
    return dgms