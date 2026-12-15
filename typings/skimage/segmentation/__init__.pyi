import numpy as np
from numpy.typing import NDArray

def expand_labels(
    label_image: NDArray[np.integer],
    distance: float = 1,
    spacing: float | tuple[float, ...] = 1,
) -> NDArray[np.int64]: ...
