import numpy as np
from numpy.typing import NDArray

def resize(
    image: NDArray[np.generic],
    output_shape: tuple[int, ...],
    order: int | None = None,
    mode: str = "reflect",
    cval: float = 0,
    clip: bool = True,
    preserve_range: bool = False,
    anti_aliasing: bool | None = None,
    anti_aliasing_sigma: float | tuple[float, ...] | None = None,
) -> NDArray[np.float64]: ...
