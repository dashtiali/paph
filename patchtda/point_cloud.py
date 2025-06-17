import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import mode, entropy, iqr
from typing import get_args
from .parameters import StatisticalMeasures, PatchToPointMethod

def _pad_image(
    image_data: np.ndarray,
    patch_size: int,
    padding_value: float
    ) -> np.ndarray:
    """Pad image to make dimensions divisible by patch size.

    Parameters
    ----------
    image_data : np.ndarray
        Input image array to be padded, shape (H, W) or (D, H, W)
    patch_size : int
        Size of patches to divide image into
    padding_value : float
        Value to use for padding pixels

    Returns
    -------
    np.ndarray
        Padded image with dimensions divisible by patch_size

    Notes
    -----
    - Padding is applied symmetrically when possible
    - If a dimension is divisible by patch_size, no padding is added
    - Uses numpy's pad function with constant mode

    Examples
    --------
    >>> img = np.random.rand(30, 45)
    >>> padded = _pad_image(img, patch_size=16, padding_value=0)
    >>> padded.shape
    (32, 48)
    """
    padding = []
    
    for dim_size in image_data.shape:
        pad = (patch_size - (dim_size % patch_size)) % patch_size
        pad_left = pad // 2
        pad_right = pad - pad_left
        padding.append((pad_left, pad_right))
    
    return np.pad(image_data, padding, mode='constant', constant_values=padding_value)

def _safe_entropy(x):
    x = np.asarray(x, dtype=float)
    shifted_x = x - np.min(x)

    total = np.sum(shifted_x)
    if total > 0:
        normalized_x = shifted_x / total
        return entropy(normalized_x)
    else:
        return 0

def generate_point_cloud(
    image_data: np.ndarray,
    padding_value: int=0,
    method: PatchToPointMethod='stats',
    stats: StatisticalMeasures=['mean', 'mode', 'median'],
    patch_size: int=3,
    n_pca_components: int=4,
    rand_seed: int=42
    ) -> np.ndarray:
    
    """Generate a point cloud representation from image data using various methods.
    
    This function transforms image data into a point cloud using either statistical measures
    or PCA dimensionality reduction on patches of the image.
    
    Parameters
    ----------
    image_data : np.ndarray
        Input image data. Can be 2D (single channel) or 3D (multiple channels).
        Shape should be (height, width) or (depth, height, width).
    padding_value : int, default=0
        Value used for padding the image edges to handle patches.
    method : str, default='stats'
        Method to convert patches to points.
        Available options: ['stats', 'pca']
    stats : list of str, default=['mean', 'mode', 'median']
        Statistical measures to compute for each patch when method='stats'.
        Available options: ['mean', 'median', 'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max']
    patch_size : int, default=3
        Size of the square (nxn) or cubic (nxnxn) patches to extract from the image.
    n_pca_components : int, default=4
        Number of components to keep when using PCA method.
    rand_seed : int, default=42
        Random seed for PCA reproducibility.
    
    Returns
    -------
    np.ndarray
        Point cloud data. Shape depends on the method used:
        - For 'stats': (n_points, n_stats) where n_points is the number of patches
            and n_stats is the number of statistical measures used.
        - For 'pca': (n_points, n_pca_components) where n_points is the number of patches.
            and n_pca_components is the number of components kept using PCA.
    
    Examples
    --------
    >>> import numpy as np
    >>> # Create a sample 3D image
    >>> img = np.random.rand(9, 9, 9)
    >>> # Generate point cloud using statistical measures
    >>> pc_stats = generate_point_cloud(img, stats=['mean', 'mode', 'median'], patch_size=3)
    >>> print(pc_stats.shape)
    (25, 2)
    >>> # Generate point cloud using PCA
    >>> pc_pca = generate_point_cloud(img, method='pca', patch_size=2, n_pca_components=3)
    >>> print(pc_pca.shape)
    (27, 3)
    
    Notes
    -----
    The function automatically pads the image to ensure all patches have the same size.
    
    Raises
    ------
    ValueError
        If the input image is not 2D or 3D,
        if an unsupported method is specified,
        or if an unsupported statistical measure is requested.
    """
        
    if method not in get_args(PatchToPointMethod):
        raise ValueError(f"Unsupported method '{method}'. Available patch to point methods: {get_args(PatchToPointMethod)}")
    
    if method == 'stats':
        # Define available statistical functions
        stats_dict = {
            'mean': lambda x: np.mean(x),
            'median': lambda x: np.median(x),
            'mode': lambda x: mode(x, axis=None).mode,
            'std': lambda x: np.std(x),
            'iqr': lambda x: iqr(x),
            'entropy': lambda x: _safe_entropy(x),
            'range': lambda x: np.max(x) - np.min(x),
            'min': lambda x: np.min(x),
            'max': lambda x: np.max(x),
        }
        
        for stat in stats:
            if stat not in stats_dict:
                raise ValueError(f"Unsupported stat '{stat}'. Available stats: {get_args(get_args(StatisticalMeasures)[0])}")

    image_data = _pad_image(image_data, patch_size, padding_value)
    
    # Get image dimensions
    if image_data.ndim == 2:
        d, h, w = 1, *image_data.shape
        image_data = image_data[np.newaxis, :, :]  # Add depth dimension for consistency
    elif image_data.ndim == 3:
        d, h, w = image_data.shape
    else:
        raise ValueError("image_data must be 2D or 3D.")
    
    point_cloud = []

    # Iterate over patches
    for z in range(0, d, patch_size):
        for y in range(0, h, patch_size):
            for x in range(0, w, patch_size):
                # Extract patch based on dimension
                if image_data.ndim == 3:
                    patch = image_data[z:z + patch_size, y:y + patch_size, x:x + patch_size]
                elif image_data.ndim == 2:
                    patch = image_data[0, y:y + patch_size, x:x + patch_size]

                # Ensure the patch is not empty
                if patch.size == 0:
                    continue

                flatten_patch = patch.flatten()

                if method == 'stats':
                    # Compute stats
                    point_data = np.array([stats_dict[s](flatten_patch) for s in stats])
                    point_cloud.append(point_data)
                    
                elif method == 'pca':
                    # Append the flattened patch to the point cloud
                    point_cloud.append(flatten_patch)

    if method == 'pca':
        pca = PCA(n_components=n_pca_components, random_state=rand_seed)
        point_cloud = pca.fit_transform(point_cloud)
        
        return point_cloud
    else:
        return np.array(point_cloud)