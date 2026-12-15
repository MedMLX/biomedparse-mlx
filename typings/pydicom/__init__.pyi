import numpy as np
from numpy.typing import NDArray

class FileDataset:
    pixel_array: NDArray[np.integer | np.floating]
    RescaleSlope: float
    RescaleIntercept: float

def dcmread(fp: str) -> FileDataset: ...
