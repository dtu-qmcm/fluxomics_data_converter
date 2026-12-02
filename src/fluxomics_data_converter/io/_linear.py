"""Linear flux formulas, as influx_si writes them in ``.cnstr``.

influx_si reads a constraint or measurement formula as a sum of
``[+|-] [coefficient *] flux`` terms with plain decimal coefficients.  The MTF
writer and parser rewrite such formulas when a symmetric reaction is split
into twin reactions (and merged back), so both need to read a formula into
coefficients and write coefficients back out.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import sympy as sp

# A flux id: starts with a letter or "_" not preceded by a word character or
# dot, so the "e" of "1e-3" is not taken for one.
_NAME = re.compile(r"(?<![\w.])[A-Za-z_][\w.]*")


def linear_terms(text: str) -> Optional[Dict[str, float]]:
    """Read a linear formula into coefficients.

    Args:
        text: E.g. ``"bmAla - 0.488*R67"`` or ``"2*(R1 + R2) - 3"``.

    Returns:
        Flux id to coefficient, with the constant under ``""``; None if the
        text is not a linear formula.
    """
    names: Dict[str, str] = {}

    def code(match: re.Match) -> str:
        return names.setdefault(match.group(0), f"x{len(names)}")

    try:
        expr = sp.expand(sp.sympify(_NAME.sub(code, text)))
    except (sp.SympifyError, TypeError, SyntaxError):
        return None
    flux_of = {sp.Symbol(coded): name for name, coded in names.items()}
    result: Dict[str, float] = {}
    for term, coefficient in expr.as_coefficients_dict().items():
        if term == 1:
            key = ""
        elif term in flux_of:
            key = flux_of[term]
        else:
            return None
        result[key] = result.get(key, 0.0) + float(coefficient)
    return {k: c for k, c in result.items() if c != 0.0}


def relation_terms(expression: str) -> Optional[Tuple[Dict[str, float], str]]:
    """Read ``lhs op rhs`` into the coefficients of ``lhs - rhs`` and *op*.

    Args:
        expression: E.g. ``"v24_a - v24_b = 0"``; without an operator the
            expression is read as ``expression == 0``.

    Returns:
        ``(coefficients, op)`` with *op* one of ``==``, ``>=``, ``<=``; None
        if a side is not linear.
    """
    match = re.match(r"^(.+?)\s*(==|>=|<=|=)\s*(.+)$", expression)
    lhs, op, rhs = (
        (match.group(1), match.group(2), match.group(3))
        if match
        else (expression, "==", "0")
    )
    left, right = linear_terms(lhs), linear_terms(rhs)
    if left is None or right is None:
        return None
    for name, coefficient in right.items():
        left[name] = left.get(name, 0.0) - coefficient
    return {k: c for k, c in left.items() if c != 0.0}, (
        "==" if op in ("=", "==") else op
    )


def decimal(value: float) -> str:
    """Write a number as a plain decimal (influx_si reads no exponents).

    Returns:
        The number without trailing zeros, e.g. ``"0.488"`` or ``"2"``.
    """
    text = f"{value:.12f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def formula_text(coefficients: Dict[str, float]) -> Tuple[str, str]:
    """Write coefficients as an influx_si formula and the value it equals.

    Args:
        coefficients: Flux id to coefficient, constant under ``""``, for the
            relation ``sum(coefficient * flux) + constant op 0``.

    Returns:
        ``(formula, value)`` for ``formula op value``, e.g.
        ``("R1 - 0.5*R2", "3")``.
    """
    terms = []
    for name, coefficient in coefficients.items():
        if not name or coefficient == 0.0:
            continue
        magnitude = decimal(abs(coefficient))
        term = name if magnitude == "1" else f"{magnitude}*{name}"
        terms.append(("-" if coefficient < 0 else "+", term))
    formula = " ".join(f"{sign} {term}" for sign, term in terms)
    if formula.startswith("+ "):
        formula = formula[2:]
    elif formula.startswith("- "):
        formula = "-" + formula[2:]
    return formula or "0", decimal(-coefficients.get("", 0.0))
