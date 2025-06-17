from typing import Literal, List

StatisticalMeasures = List[Literal['mean', 'median', 'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max']]
PatchToPointMethod = Literal['stats', 'pca']
FiltrationMethod = Literal['alpha', 'rips']
HomologyDimension = Literal[0, 1, 2]