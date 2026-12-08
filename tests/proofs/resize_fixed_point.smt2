; Proof of uint8 separable bicubic fixed-point invariants
; (src/biomedparse_mlx/resize.py: _uint8_bicubic_weights & resize_uint8_bicubic).
;
; Fragment: QF_LIA (linear integer arithmetic, decidable).
; Proves:
; 1. Int16 weight bound (|w_i| <= 32767) and uint8 pixel domain [0, 255] keep the
;    4-tap accumulator strictly inside signed 32-bit int [-2^31, 2^31 - 1].
; 2. For constant pixel value c in [0, 255] and fixed-point weight sum within
;    +-2 of 2^14 = 16384 (worst-case rounding across 4 merged taps), rounding
;    with half-up bias (total + 2^13) div 2^14 recovers c exactly.
; 3. Clamping the shifted result to [0, 255] preserves the uint8 range across
;    separable horizontal and vertical passes.

(set-logic QF_LIA)

; 1. Worst-case 4-tap accumulator bounds (linear in weights for extreme pixels 0 and 255):
(declare-const w0 Int)
(declare-const w1 Int)
(declare-const w2 Int)
(declare-const w3 Int)
(assert (and (<= -32767 w0) (<= w0 32767)))
(assert (and (<= -32767 w1) (<= w1 32767)))
(assert (and (<= -32767 w2) (<= w2 32767)))
(assert (and (<= -32767 w3) (<= w3 32767)))

; Since 0 <= x_i <= 255, each term x_i * w_i lies between -255*|w_i| and 255*|w_i|.
(declare-const abs0 Int)
(declare-const abs1 Int)
(declare-const abs2 Int)
(declare-const abs3 Int)
(assert (= abs0 (ite (>= w0 0) w0 (- w0))))
(assert (= abs1 (ite (>= w1 0) w1 (- w1))))
(assert (= abs2 (ite (>= w2 0) w2 (- w2))))
(assert (= abs3 (ite (>= w3 0) w3 (- w3))))

(declare-const max_abs_total Int)
(assert (= max_abs_total (* 255 (+ abs0 abs1 abs2 abs3))))

; 2. Constant-image preservation at precision p = 14 (2^14 = 16384, half = 8192):
; With partition of unity and rounding of at most 4 taps, |sum_w - 16384| <= 2.
; Expand the 5 linear cases delta in {-2, -1, 0, 1, 2} so all terms stay QF_LIA.
(declare-const c Int)
(assert (and (<= 0 c) (<= c 255)))
(declare-const delta Int)
(assert (and (<= -2 delta) (<= delta 2)))

(declare-const total_const Int)
(assert (=> (= delta -2) (= total_const (* 16382 c))))
(assert (=> (= delta -1) (= total_const (* 16383 c))))
(assert (=> (= delta 0)  (= total_const (* 16384 c))))
(assert (=> (= delta 1)  (= total_const (* 16385 c))))
(assert (=> (= delta 2)  (= total_const (* 16386 c))))

(declare-const rounded_const Int)
(assert (= rounded_const (div (+ total_const 8192) 16384)))

; 3. Arbitrary shifted output clamping preserves [0, 255]:
(declare-const shifted Int)
(declare-const clamped Int)
(assert (= clamped (ite (< shifted 0) 0 (ite (> shifted 255) 255 shifted))))

; Negate conjunction of all invariants:
(assert (not
  (and
    ; No int32 overflow (even after adding half-bias 2^21 <= 2097152):
    (<= (+ max_abs_total 2097152) 2147483647)
    (>= (- (- max_abs_total) 2097152) -2147483648)
    ; Constant uint8 signal recovers exact c:
    (= rounded_const c)
    ; Clamped output stays in [0, 255]:
    (and (<= 0 clamped) (<= clamped 255)))))

(check-sat)
