"""Safe AST-based math engine for evaluating <calc>...</calc> expressions on [[AMOUNT_N]] tokens."""

from __future__ import annotations

import ast
import logging
import math
import re
from dataclasses import dataclass

from backend.vault import Vault

logger = logging.getLogger(__name__)

CALC_TAG_RE = re.compile(r"<calc>(.*?)</calc>", re.IGNORECASE | re.DOTALL)
ANY_TOKEN_RE = re.compile(r"\[\[([^\]]+)\]\]")
AMOUNT_TOKEN_RE = re.compile(r"^\s*amount\s*_\s*(\d+)\s*$", re.IGNORECASE)

_PREFIX_AMOUNT_RE = re.compile(
    r"^\s*(?P<cur>₹|\$|€|Rs\.?|INR|USD|EUR)\s*(?P<num>(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:/-)?\s*$",
    re.IGNORECASE,
)
_SUFFIX_AMOUNT_RE = re.compile(
    r"^\s*(?P<num>(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(?P<cur>INR|USD|EUR|Rs\.?|rupees?|dollars?|euros?)|(?P<slash>/-))\s*$",
    re.IGNORECASE,
)

UNVERIFIED_PLACEHOLDER = "[calculation could not be verified]"

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


@dataclass(frozen=True)
class ParsedAmount:
    """Numeric value and normalized currency metadata extracted from a vaulted amount string."""

    value: float
    family: str | None
    symbol: str | None


@dataclass(frozen=True)
class MathEvalResult:
    """Result of evaluating all <calc> tags in a raw LLM response."""

    text: str
    calculations: list[dict[str, str]]


def _classify_currency(raw_cur: str) -> tuple[str, str]:
    """Map a raw currency string to (currency_family, display_prefix)."""
    cleaned = raw_cur.strip()
    lowered = cleaned.lower().rstrip(".")
    if lowered in {"₹", "rs", "inr", "rupee", "rupees", "/-"} or cleaned == "₹":
        if cleaned == "₹":
            symbol = "₹"
        elif lowered == "inr":
            symbol = "INR "
        elif lowered in {"rupee", "rupees", "/-"}:
            symbol = "₹"
        else:
            symbol = "Rs. "
        return "INR", symbol
    if lowered in {"$", "usd", "dollar", "dollars"} or cleaned == "$":
        return "USD", "$"
    if lowered in {"€", "eur", "euro", "euros"} or cleaned == "€":
        return "EUR", "€"
    raise ValueError("Unsupported currency format")


def parse_amount(raw: str) -> ParsedAmount:
    """Parse an amount string (including Indian/Western grouping and currency symbols)."""
    if not raw or not isinstance(raw, str):
        raise ValueError("Amount string must be non-empty")

    match = _PREFIX_AMOUNT_RE.match(raw) or _SUFFIX_AMOUNT_RE.match(raw)
    if not match:
        raise ValueError("Could not parse vaulted amount string")

    cur_token = match.groupdict().get("cur") or match.groupdict().get("slash") or ""
    family, symbol = _classify_currency(cur_token)
    numeric_str = match.group("num").replace(",", "")
    value = float(numeric_str)
    if not math.isfinite(value):
        raise ValueError("Non-finite amount value")
    return ParsedAmount(value=value, family=family, symbol=symbol)


def _format_indian_digits(int_part: str) -> str:
    """Apply Indian digit grouping (e.g., 125000 -> 1,25,000) to an integer string."""
    if len(int_part) <= 3:
        return int_part
    last_three = int_part[-3:]
    rest = int_part[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return ",".join(groups) + "," + last_three


def format_result(value: float, parsed_amounts: list[ParsedAmount]) -> str:
    """Format an evaluated numeric result according to currency consistency rules."""
    if not math.isfinite(value):
        raise ValueError("Non-finite calculation result")

    rounded = round(value, 2)
    if rounded == 0:
        rounded = 0.0

    sign = "-" if rounded < 0 else ""
    abs_val = abs(rounded)

    families = {a.family for a in parsed_amounts if a.family is not None}
    if len(families) == 1:
        family = next(iter(families))
        symbols = {a.symbol for a in parsed_amounts if a.symbol is not None}
        if family == "INR":
            prefix = next(iter(symbols)) if len(symbols) == 1 else "₹"
            int_part, dec_part = f"{abs_val:.2f}".split(".")
            return f"{sign}{prefix}{_format_indian_digits(int_part)}.{dec_part}"
        prefix = "$" if family == "USD" else "€"
        return f"{sign}{prefix}{abs_val:,.2f}"

    return f"{sign}{abs_val:.2f}"


def _eval_ast_node(node: ast.AST) -> float:
    """Safely evaluate an AST node containing only arithmetic, literals, and round()."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are permitted")
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("Non-finite constant")
        return val

    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0.0:
            raise ValueError("Division by zero")
        result = float(op_fn(left, right))
        if not math.isfinite(result):
            raise ValueError("Non-finite arithmetic result")
        return result

    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id != "round"
            or node.keywords
            or not (1 <= len(node.args) <= 2)
        ):
            raise ValueError("Only round(x[, ndigits]) calls are permitted")
        number = _eval_ast_node(node.args[0])
        if len(node.args) == 1:
            return float(round(number))
        ndigits_float = _eval_ast_node(node.args[1])
        if not ndigits_float.is_integer() or abs(ndigits_float) > 10:
            raise ValueError("round() ndigits must be a small integer")
        return float(round(number, int(ndigits_float)))

    raise ValueError(f"Disallowed AST construct: {type(node).__name__}")


def safe_eval_arithmetic(expression: str) -> float:
    """Parse and evaluate a sanitized arithmetic expression without eval/exec."""
    tree = ast.parse(expression.strip(), mode="eval")
    return _eval_ast_node(tree)


def _evaluate_single_calc(
    session_id: str,
    expr: str,
    token_map: dict[str, str],
) -> str:
    """Substitute [[AMOUNT_N]] tokens from token_map and safely evaluate expr."""
    parsed_amounts: list[ParsedAmount] = []

    def _replace_token(match: re.Match[str]) -> str:
        inner = match.group(1)
        amt_match = AMOUNT_TOKEN_RE.match(inner)
        if not amt_match:
            raise ValueError(f"Non-AMOUNT token inside <calc>: [[{inner}]]")
        canonical = f"[[AMOUNT_{amt_match.group(1)}]]"
        raw_val = token_map.get(canonical)
        if raw_val is None:
            raise ValueError(f"Unknown token {canonical} for session {session_id}")
        parsed = parse_amount(raw_val)
        parsed_amounts.append(parsed)
        return repr(parsed.value)

    substituted = ANY_TOKEN_RE.sub(_replace_token, expr)
    if "[" in substituted or "]" in substituted:
        raise ValueError("Unexpected brackets remaining in <calc> expression")

    numeric_result = safe_eval_arithmetic(substituted)
    return format_result(numeric_result, parsed_amounts)


def evaluate_response(session_id: str, raw_response: str, vault: Vault) -> MathEvalResult:
    """Evaluate all <calc>...</calc> tags in raw_response BEFORE token restoration."""
    if not raw_response or "<calc>" not in raw_response.lower():
        return MathEvalResult(text=raw_response, calculations=[])

    token_map = vault.get_session_map(session_id)
    calculations: list[dict[str, str]] = []

    def _substitute_tag(match: re.Match[str]) -> str:
        expr = match.group(1).strip()
        if not expr:
            logger.warning("Empty <calc> tag encountered in session %s", session_id)
            return UNVERIFIED_PLACEHOLDER
        try:
            formatted = _evaluate_single_calc(session_id, expr, token_map)
        except Exception as exc:
            logger.warning(
                "Could not verify <calc> expression in session %s (%s)",
                session_id,
                type(exc).__name__,
            )
            return UNVERIFIED_PLACEHOLDER

        calculations.append({"expression_with_tokens": expr, "result": formatted})
        return formatted

    evaluated_text = CALC_TAG_RE.sub(_substitute_tag, raw_response)
    return MathEvalResult(text=evaluated_text, calculations=calculations)
