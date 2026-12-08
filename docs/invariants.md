# Formal Invariants

Mathematical invariants verified by Z3 SMT2 proofs in `tests/proofs/` and
property-based tests in `tests/test_properties.py`.

## Decoder Boltzmann Softmax (`tests/proofs/decoder_softmax.smt2`)

In `BoltzFormer.prediction_heads` (`src/biomedparse_mlx/decoder.py`), positions
with `probabilities < mask_threshold` are eligible for attention-mask sampling
at temperature `temp = base_temperature / (2 + layer_id)`.

- **Max-shift stability**: When at least one position is eligible, subtracting
  `max_scaled = max(eligible ? scaled : -inf)` bounds all shifted eligible
  logits to `<= 0` with at least one `0`, so unnormalized weights lie in
  `[0, 1]` and their sum `W` is at least `1.0`. This prevents `exp` overflow
  to `inf` (and `inf / inf = NaN`) when `1 / temp > 88.7`.
- **All-ineligible denominator guard**: When no position is eligible
  (`probabilities >= mask_threshold` everywhere), `safe_max = 0.0`, every
  weight is `0.0`, `W = 0.0`, and `where(W > 0, weights / max(W, 1.0), 0.0)`
  returns `0.0` without `0 / 0 = NaN`, keeping all attention positions open.

## Separable Uint8 Bicubic Fixed-Point Resize (`tests/proofs/resize_fixed_point.smt2`)

In `resize_uint8_bicubic` (`src/biomedparse_mlx/resize.py`), width then height
are resampled in signed 32-bit fixed-point arithmetic using `_uint8_bicubic_weights`:

- **Accumulator non-overflow**: Weights fit in signed `int16` (`|w_i| <= 32767`)
  and inputs are `uint8` (`[0, 255]`), so the 4-tap sum plus rounding bias
  never overflows `int32` (`<= 33,422,340 + 2^21 << 2^31 - 1`).
- **Constant-input preservation**: For constant `uint8` planes `c in [0, 255]`
  and precision `p = 14` with 4-tap weight rounding error at most `+-2`,
  `(total + 2^(p - 1)) >> p` recovers `c` exactly.
- **Per-axis domain closure**: Clamping to `[0, 255]` after each axis keeps
  intermediate and final values in `uint8`.

## Postprocess Threshold Consistency (`tests/proofs/threshold_boundary.smt2`)

In `postprocess` (`src/biomedparse_mlx/pipeline.py`), the single-prompt branch
(`count == 1`) uses strict `scores > threshold` (matching `image2d.py` and
upstream BioMedParse v2) while the multi-prompt NMS branch (`count > 1`) uses
`scores >= threshold`:

- **Off-boundary equivalence**: When extra prompts are inactive (`score <
  threshold` or mask probabilities `<= 0.5`) and `s1 != threshold`, single- and
  multi-prompt branches produce identical foreground/background decisions.
- **Exact boundary contract**: At `s1 == threshold` with `m1 > 0.5`, single-prompt
  rejects foreground while multi-prompt keeps prompt 1.
- **Background tie-breaking**: Pixels with mask probability `<= 0.5` always
  resolve to background (`0`), matching the `selected_area > 0` guard in the
  multi-prompt branch.
