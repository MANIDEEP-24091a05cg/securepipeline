"""Unit tests for the safe AST math engine and Indian/Western amount formatting."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from backend.math_engine import UNVERIFIED_PLACEHOLDER, evaluate_response, parse_amount
from backend.vault import Vault


@pytest.fixture()
def vault_with_amounts(tmp_path: Path) -> tuple[Vault, str]:
    """Create a Vault session seeded with fake AMOUNT tokens in multiple currencies."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    sid = vault.create_session()
    vault.get_or_create_token(sid, "AMOUNT", "₹1,25,000.50")  # [[AMOUNT_1]]
    vault.get_or_create_token(sid, "AMOUNT", "Rs. 500")       # [[AMOUNT_2]]
    vault.get_or_create_token(sid, "AMOUNT", "$1,200.00")     # [[AMOUNT_3]]
    vault.get_or_create_token(sid, "AMOUNT", "€500.00")       # [[AMOUNT_4]]
    vault.get_or_create_token(sid, "AMOUNT", "INR 2,500")     # [[AMOUNT_5]]
    vault.get_or_create_token(sid, "PERSON", "Ravi Kumar")    # [[PERSON_1]]
    return vault, sid


def test_parse_amount_indian_and_western_formats() -> None:
    """parse_amount supports Indian grouping, Western grouping, prefix and suffix currencies."""
    a1 = parse_amount("₹1,25,000.50")
    assert (a1.value, a1.family, a1.symbol) == (125000.5, "INR", "₹")

    a2 = parse_amount("Rs. 500")
    assert (a2.value, a2.family, a2.symbol) == (500.0, "INR", "Rs. ")

    a3 = parse_amount("1,200.00 USD")
    assert (a3.value, a3.family, a3.symbol) == (1200.0, "USD", "$")

    with pytest.raises(ValueError):
        parse_amount("INR 2.5 lakh")


def test_evaluate_indian_and_western_currency_formatting(
    vault_with_amounts: tuple[Vault, str],
) -> None:
    """Single-currency expressions preserve symbol and regional digit grouping."""
    vault, sid = vault_with_amounts

    raw = (
        "Tax on [[AMOUNT_1]] is <calc>[[AMOUNT_1]] * 0.18</calc>. "
        "Double [[AMOUNT_2]] is <calc>[[AMOUNT_2]] * 2</calc>. "
        "US fee is <calc>round([[AMOUNT_3]] * 1.125, 2)</calc>. "
        "EUR fee is <calc>[[AMOUNT_4]] + 500</calc>."
    )
    res = evaluate_response(sid, raw, vault)

    assert "₹22,500.09" in res.text
    assert "Rs. 1,000.00" in res.text
    assert "$1,350.00" in res.text
    assert "€1,000.00" in res.text
    assert len(res.calculations) == 4
    assert res.calculations[0] == {
        "expression_with_tokens": "[[AMOUNT_1]] * 0.18",
        "result": "₹22,500.09",
    }


def test_evaluate_mixed_inr_prefixes_and_mixed_or_no_currency(
    vault_with_amounts: tuple[Vault, str],
) -> None:
    """INR variants format with Indian grouping; mixed or no currency outputs plain 2-decimal number."""
    vault, sid = vault_with_amounts

    raw = (
        "Combined INR: <calc>[[AMOUNT_1]] + [[AMOUNT_5]]</calc>. "
        "Mixed USD+EUR: <calc>[[AMOUNT_3]] + [[AMOUNT_4]]</calc>. "
        "Pure literals: <calc>(100 + 50) / 4</calc>."
    )
    res = evaluate_response(sid, raw, vault)

    assert "₹1,27,500.50" in res.text
    assert "1700.00" in res.text
    assert "37.50" in res.text


@pytest.mark.parametrize(
    "bad_expr",
    [
        "[[PERSON_1]] + 10",
        "[[AMOUNT_99]] * 2",
        "__import__('os').system('echo pwned')",
        "abs(-10)",
        "2 ** 10",
        "10 // 3",
        "10 % 3",
        "[[AMOUNT_1]] / 0",
        "round(10.5, ndigits=1)",
        "",
    ],
)
def test_unsafe_or_invalid_calc_expressions_are_rejected(
    vault_with_amounts: tuple[Vault, str],
    caplog: pytest.LogCaptureFixture,
    bad_expr: str,
) -> None:
    """Disallowed tokens, unknown tokens, unsafe AST constructs, and div-by-zero fail safely."""
    vault, sid = vault_with_amounts

    with caplog.at_level(logging.WARNING):
        res = evaluate_response(sid, f"Result: <calc>{bad_expr}</calc>", vault)

    assert res.text == f"Result: {UNVERIFIED_PLACEHOLDER}"
    assert res.calculations == []
    assert caplog.records
