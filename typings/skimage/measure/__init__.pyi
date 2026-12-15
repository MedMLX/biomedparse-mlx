import numpy as np
from numpy.typing import NDArray

def label(
    label_image: NDArray[np.generic],
    background: int | None = None,
    return_num: bool = False,
    connectivity: int | None = None,
) -> NDArray[np.int64]: ...
