"""Solveur HiGHS (paquet highspy) : programmes lineaires (LP) et quadratiques (QP).

Ce fichier est le seul a parler directement au solveur. Il propose deux fonctions :

solve_lp resout le LP :
    minimiser    c^T z
    sous         A_ub z <= b_ub
                 A_eq z  = b_eq
                 lb <= z <= ub          (les bornes peuvent etre infinies)

solve_qp resout le QP :
    minimiser    c^T z + 1/2 z^T Q z
    sous         A_eq z  = b_eq
                 lb <= z <= ub          (Q symetrique semi-definie positive)

HiGHS attend les contraintes sous la forme  row_lower <= A z <= row_upper : une contrainte
"<=" devient l'intervalle (-inf, b_ub] et une egalite devient [b_eq, b_eq].
Si HiGHS ne trouve pas de solution optimale, on leve une erreur : on n'utilise jamais
des poids non optimaux.
"""

import highspy
import numpy as np
import scipy.sparse as sp


def _highs_inf(a):
    """Remplace les infinis de numpy (+inf, -inf) par la valeur infinie propre a HiGHS."""
    a = np.asarray(a, dtype=float).copy()
    a[np.isposinf(a)] = highspy.kHighsInf
    a[np.isneginf(a)] = -highspy.kHighsInf
    return a


def _make_lp(c, A, row_lower, row_upper, lb, ub):
    """Construit l'objet HighsLp qui decrit le probleme pour HiGHS.

    La matrice A est passee au format creux "par colonnes" (CSC) : pour chaque colonne, on
    donne la position de depart (start), les numeros de ligne (index) et les valeurs non
    nulles (value).
    """
    A = sp.csc_matrix(A)  # format creux par colonnes ; les zeros ne sont pas stockes
    lp = highspy.HighsLp()
    lp.num_col_ = len(c)  # nombre de variables
    lp.num_row_ = A.shape[0]  # nombre de contraintes
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_ = _highs_inf(lb)
    lp.col_upper_ = _highs_inf(ub)
    lp.row_lower_ = _highs_inf(row_lower)
    lp.row_upper_ = _highs_inf(row_upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    return lp


def solve_lp(c, A_ub, b_ub, A_eq, b_eq, lb, ub):
    """Resout le LP decrit en tete de fichier et renvoie (z optimal, valeur optimale).

    Les contraintes d'inegalite et d'egalite sont empilees dans une seule matrice A :
    d'abord les lignes A_ub, puis les lignes A_eq.
    """
    A = np.vstack([A_ub, A_eq])
    # bornes des lignes : (-inf, b_ub] pour les inegalites, [b_eq, b_eq] pour les egalites
    row_lower = np.concatenate([np.full(len(b_ub), -np.inf), b_eq])
    row_upper = np.concatenate([b_ub, b_eq])

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)  # pas d'affichage du solveur
    h.passModel(_make_lp(c, A, row_lower, row_upper, lb, ub))
    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"HiGHS LP : statut {h.modelStatusToString(status)}.")
    z = np.array(h.getSolution().col_value, dtype=float)
    return z, float(h.getInfo().objective_function_value)


def solve_qp(c, Q, A_eq, b_eq, lb, ub, iteration_limit=100_000, time_limit=30.0):
    """Resout le QP decrit en tete de fichier et renvoie z optimal.

    Mise a l'echelle : l'objectif est multiplie par 1 / max|Q_ij|, ce qui ne change pas la
    solution. Sans elle, le QP de HiGHS 1.16 peut boucler indefiniment sur les problemes de
    Markowitz hebdomadaires (Q de l'ordre de 1e-4, presque lineaires). Les limites
    d'iterations et de temps transforment un eventuel blocage en erreur.
    """
    Q = np.asarray(Q, dtype=float)
    qmax = np.abs(Q).max()
    scale = 1.0 / qmax if qmax > 0 else 1.0
    c = np.asarray(c, dtype=float) * scale
    Q = Q * scale

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("qp_iteration_limit", int(iteration_limit))
    h.setOptionValue("time_limit", float(time_limit))
    # partie lineaire : seulement les egalites, donc row_lower = row_upper = b_eq
    h.passModel(_make_lp(c, A_eq, b_eq, b_eq, lb, ub))

    # Hessienne Q : HiGHS attend son triangle inferieur, stocke par colonnes.
    L = sp.csc_matrix(np.tril(Q))
    hess = highspy.HighsHessian()
    hess.dim_ = len(c)
    hess.format_ = highspy.HessianFormat.kTriangular
    hess.start_ = L.indptr.astype(np.int32)
    hess.index_ = L.indices.astype(np.int32)
    hess.value_ = L.data.astype(float)
    h.passHessian(hess)

    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"HiGHS QP : statut {h.modelStatusToString(status)}.")
    return np.array(h.getSolution().col_value, dtype=float)
