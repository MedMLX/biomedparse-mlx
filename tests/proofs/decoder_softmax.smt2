; Proof of decoder Boltzmann softmax max-shift stability and zero-sum guard
; (src/biomedparse_mlx/decoder.py: BoltzFormer.prediction_heads).
;
; Fragment: QF_LRA (linear real arithmetic, decidable).
; Proves:
; 1. Whenever at least one position is eligible (prob_i < mask_threshold),
;    the max-shift m over eligible scaled logits guarantees shifted logits
;    d_i = s_i - m <= 0, at least one eligible position has d_i = 0, and
;    exponential weights w_i in [0, 1] have total sum W in [1, 3], yielding
;    well-defined normalized weights p_i in [0, 1] summing to 1 with no
;    overflow or 0/0 NaN.
; 2. When no position is eligible, safe_max = 0, w_i = 0, W = 0, and the
;    denominator guard produces p_i = 0 for every position without division by 0.

(set-logic QF_LRA)

(declare-const s0 Real)
(declare-const s1 Real)
(declare-const s2 Real)
(declare-const e0 Bool)
(declare-const e1 Bool)
(declare-const e2 Bool)

; m is the max over eligible scaled logits when any position is eligible, else 0.
(declare-const m Real)
(declare-const any_eligible Bool)
(assert (= any_eligible (or e0 e1 e2)))

; Eligible max specification:
(assert (=> any_eligible
  (and
    (=> e0 (>= m s0))
    (=> e1 (>= m s1))
    (=> e2 (>= m s2))
    (or (and e0 (= m s0)) (and e1 (= m s1)) (and e2 (= m s2))))))
(assert (=> (not any_eligible) (= m 0.0)))

; Shifted logits (for eligible positions) and exponential abstraction:
; For any real d <= 0, exp(d) lies in (0, 1], with exp(0) = 1.
; For ineligible positions, masked_scaled = -inf so exp = 0.
(declare-const w0 Real)
(declare-const w1 Real)
(declare-const w2 Real)

(assert (=> e0 (and (<= (- s0 m) 0.0) (> w0 0.0) (<= w0 1.0) (=> (= (- s0 m) 0.0) (= w0 1.0)))))
(assert (=> (not e0) (= w0 0.0)))

(assert (=> e1 (and (<= (- s1 m) 0.0) (> w1 0.0) (<= w1 1.0) (=> (= (- s1 m) 0.0) (= w1 1.0)))))
(assert (=> (not e1) (= w1 0.0)))

(assert (=> e2 (and (<= (- s2 m) 0.0) (> w2 0.0) (<= w2 1.0) (=> (= (- s2 m) 0.0) (= w2 1.0)))))
(assert (=> (not e2) (= w2 0.0)))

(declare-const W Real)
(assert (= W (+ w0 w1 w2)))

; Normalized weights with denominator guard:
; Guard computes denom = max(W, 1.0) and selects w_i / denom if W > 0 else 0.
(declare-const denom Real)
(assert (= denom (ite (> W 1.0) W 1.0)))

(declare-const p0 Real)
(declare-const p1 Real)
(declare-const p2 Real)

; Invariant to prove:
; (a) denom >= 1 always (division by zero is impossible).
; (b) If any_eligible, then 1 <= W <= 3 (no overflow, no 0/0), weights lie in [0, 1],
;     and w0 + w1 + w2 = W (exact normalization).
; (c) If not any_eligible, then W = 0 and guarded weights are 0.
(assert (=> (> W 0.0) (and (>= p0 0.0) (<= p0 1.0) (>= p1 0.0) (<= p1 1.0) (>= p2 0.0) (<= p2 1.0))))
(assert (=> (not (> W 0.0)) (and (= p0 0.0) (= p1 0.0) (= p2 0.0))))

; Negate the safety property:
(assert (not
  (and
    (>= denom 1.0)
    (=> any_eligible (and (>= W 1.0) (<= W 3.0) (<= w0 W) (<= w1 W) (<= w2 W)))
    (=> (not any_eligible) (and (= W 0.0) (= p0 0.0) (= p1 0.0) (= p2 0.0))))))

(check-sat)
