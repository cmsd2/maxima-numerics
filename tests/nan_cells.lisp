;;; nan_cells.lisp — test helper: a Maxima list (nested lists allowed)
;;; with each NaN replaced by the symbol nan.  Maxima can't print, compare
;;; or simplify a NaN without a floating-point trap, so tests look at
;;; NaN cells through this.

(in-package #:maxima)

(defun $nan_cells (x)
  (cond ((and (floatp x) #+sbcl (sb-ext:float-nan-p x) #-sbcl (/= x x)) '$nan)
        ((and (consp x) (consp (car x)) (eq (caar x) 'mlist))
         (cons '(mlist simp) (mapcar #'$nan_cells (cdr x))))
        (t x)))
