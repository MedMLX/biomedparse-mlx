; Proof of postprocess existence-threshold contract across count == 1 and count > 1
; (src/biomedparse_mlx/pipeline.py: postprocess).
;
; Fragment: QF_LRA (linear real arithmetic, decidable).
; Proves:
; 1. Away from the exact boundary (s1 != threshold), count == 1 (> threshold)
;    and count > 1 (>= threshold) agree whenever extra prompts are inactive.
; 2. At the exact boundary s1 == threshold with mask probability m1 > 0.5,
;    single-prompt returns background while multi-prompt NMS keeps prompt 1.
; 3. Whenever m1 <= 0.5, background (0.5) wins in both branches.

(set-logic QF_LRA)

(declare-const threshold Real)
(declare-const s1 Real)
(declare-const m1 Real)
(declare-const s2 Real)
(declare-const m2 Real)

(assert (and (<= 0.0 threshold) (<= threshold 1.0)))
(assert (and (<= 0.0 s1) (<= s1 1.0)))
(assert (and (<= 0.0 m1) (<= m1 1.0)))
(assert (and (<= 0.0 s2) (<= s2 1.0)))
(assert (and (<= 0.0 m2) (<= m2 1.0)))

; Prompt 2 is inactive (either its existence score is below threshold or its
; mask probability never exceeds 0.5).
(assert (or (< s2 threshold) (<= m2 0.5)))

; Single-prompt branch (upstream predict_image / 3D single prompt uses > threshold):
; Background has reference score 0.5; argmax([0.5, p1]) picks foreground 1 iff p1 > 0.5.
(declare-const p1_single Real)
(assert (= p1_single (ite (> s1 threshold) m1 0.0)))
(declare-const fg_single Bool)
(assert (= fg_single (> p1_single 0.5)))

; Multi-prompt NMS branch:
; Prompt 1 is kept iff s1 >= threshold and its mask has some pixel > 0.5.
; Prompt 2 cannot be kept because s2 < threshold or its mask is empty (<= 0.5).
(declare-const keep1_multi Bool)
(assert (= keep1_multi (and (>= s1 threshold) (> m1 0.5))))
(declare-const p1_multi Real)
(assert (= p1_multi (ite keep1_multi m1 0.0)))
(declare-const fg_multi Bool)
(assert (= fg_multi (> p1_multi 0.5)))

; Negate contract:
(assert (not
  (and
    (=> (not (= s1 threshold)) (= fg_single fg_multi))
    (=> (and (= s1 threshold) (> m1 0.5)) (and (not fg_single) fg_multi))
    (=> (<= m1 0.5) (and (not fg_single) (not fg_multi))))))

(check-sat)
