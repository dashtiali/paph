from typing import Literal, List

StatisticalMeasures = List[Literal['mean', 'median', 'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max']]
FiltrationMethod = Literal['lowerstar', 'walpha', 'alpha', 'rips']
HomologyDimension = Literal[0, 1, 2]

ALL_DESCRIPTORS = ['mean', 'median', 'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max']
