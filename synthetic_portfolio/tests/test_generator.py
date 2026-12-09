
"""Tests for the SYNTHETIC portfolio generator (tiny config, no real data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from generate_synthetic_portfolio import (
    OUTPUT_COLUMNS,
    _build_customers,
    apportion,
    generate,
)
from verify_synthetic_portfolio import run_checks


CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "synthetic_config_v1.json").read_text()
)

CONFIG["total_accounts"] = 400

CODES = {
    district: 500 + i
    for i, district in enumerate(CONFIG["district_population_2011"])
}


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    rows = [
        {
            "pincode": str(515000 + 10 * code + k),
            "district_code": str(code),
            "mapping_status": "mapped",
        }
        for code in CODES.values()
        for k in range(1, 5)
    ]

    rows.append(
        {
            "pincode": "515999",
            "district_code": "",
            "mapping_status": "ambiguous_district",
        }
    )

    return pd.DataFrame(rows)


def test_apportion_sums_exactly() -> None:
    counts = apportion(5000, CONFIG["district_population_2011"])

    assert sum(counts.values()) == 5000
    assert all(v >= 1 for v in counts.values())


def test_same_seed_is_identical_and_other_seed_differs(
    reference: pd.DataFrame,
) -> None:
    a = generate(CONFIG, reference, CODES)
    b = generate(CONFIG, reference, CODES)
    c = generate({**CONFIG, "seed": 7}, reference, CODES)

    pd.testing.assert_frame_equal(a, b)
    assert not a[OUTPUT_COLUMNS].equals(c[OUTPUT_COLUMNS])


def test_columns_and_row_count(reference: pd.DataFrame) -> None:
    frame = generate(CONFIG, reference, CODES)

    assert list(frame[OUTPUT_COLUMNS].columns) == OUTPUT_COLUMNS
    assert len(frame) == 400


def test_ruleset_checks_all_pass(reference: pd.DataFrame) -> None:
    frame = generate(CONFIG, reference, CODES).astype(str)

    cfg = {
        **CONFIG,
        "t5_tolerance_pp": {
            "small_district_rows": 150,
            "small": 15,
            "large": 15,
        },
    }

    failures = [
        result
        for result in run_checks(frame, cfg, reference, CODES, set())
        if not result[1]
    ]

    assert failures == []


def test_ambiguous_pincode_never_used(reference: pd.DataFrame) -> None:
    frame = generate(CONFIG, reference, CODES)

    assert "515999" not in set(frame["pincode"])


def test_avoided_values_not_reused(reference: pd.DataFrame) -> None:
    first = generate(CONFIG, reference, CODES)

    avoid = (
        set(first["account number"])
        | set(first["customer name"])
    )

    second = generate(CONFIG, reference, CODES, avoid)

    assert not set(second["account number"]) & avoid
    assert not set(second["customer name"]) & set(first["customer name"])


def test_two_account_customer_share(reference: pd.DataFrame) -> None:
    cfg = {**CONFIG, "total_accounts": 5000}

    frame = generate(cfg, reference, CODES)

    per_customer = frame.groupby("customer ID").size()

    assert per_customer.max() == 2

    share = 100 * (per_customer == 2).sum() / len(per_customer)

    assert abs(
        share - cfg["customers_with_two_accounts_percent"]
    ) < 0.5


def test_verifier_rejects_product_mix_distortion(
    reference: pd.DataFrame,
) -> None:
    cfg = {**CONFIG, "total_accounts": 5000}

    frame = generate(cfg, reference, CODES).astype(str)

    first = frame["_district"].iloc[0]
    ix = frame.index[frame["_district"] == first]

    row = cfg["product_mix_percent"][0]

    for column in ("scheme code", "facility type", "agri sector"):
        frame.loc[ix, column] = row[column]

    result = run_checks(frame, cfg, reference, CODES, set())

    assert any(
        not passed and check_id.startswith("T5")
        for check_id, passed, _ in result
    )


def test_avoided_name_is_never_reused() -> None:
    cfg = {
        "customers_with_two_accounts_percent": 0,
        "place_name_lists": {
            "given_names": ["Ravi"],
            "surnames": ["Kumar"],
            "house": ["Green House"],
            "area": ["Main Road"],
            "locality": ["Central Area"],
        },
        "city_of_district": {
            "Test District": "Test City",
        },
    }

    # The only base combination is avoided. A suffixed variant such as
    # "Ravi Kumar B" is still that name, so generation must fail clearly
    # instead of reusing it.
    with pytest.raises(ValueError, match="unique customer name"):
        _build_customers(
            np.random.default_rng(1),
            cfg,
            "Test District",
            1,
            ["500001"],
            ["BR1"],
            ["Test Branch"],
            [1],
            {"  RAVI   KUMAR "},
        )


def test_avoided_name_not_reused_when_alternatives_exist() -> None:
    cfg = {
        "customers_with_two_accounts_percent": 0,
        "place_name_lists": {
            "given_names": ["Ravi", "Sita"],
            "surnames": ["Kumar"],
            "house": ["Green House"],
            "area": ["Main Road"],
            "locality": ["Central Area"],
        },
        "city_of_district": {"Test District": "Test City"},
    }
    customers, _ = _build_customers(
        np.random.default_rng(1), cfg, "Test District", 1,
        ["500001"], ["BR1"], ["Test Branch"], [1], {"ravi kumar"},
    )
    assert not customers[0]["customer name"].casefold().startswith("ravi kumar")


def test_exhausted_name_pool_raises_clear_error() -> None:
    cfg = {
        "customers_with_two_accounts_percent": 0,
        "place_name_lists": {
            "given_names": ["Ravi"],
            "surnames": ["Kumar"],
            "house": ["Green House"],
            "area": ["Main Road"],
            "locality": ["Central Area"],
        },
        "city_of_district": {
            "Test District": "Test City",
        },
    }

    # Base 1x1 plus 10 deterministic suffixes = 10 max synthetic combinations.
    # Avoid them all to force a clear exhaustion error.
    avoid = {f"Ravi Kumar{s}".strip().casefold() for s in ["", " B", " C", " D", " E", " F", " G", " H", " J", " K"]}
    with pytest.raises(ValueError, match="Unable to generate a unique customer name"):
        _build_customers(
            np.random.default_rng(1),
            cfg,
            "Test District",
            1,
            ["500001"],
            ["BR1"],
            ["Test Branch"],
            [1],
            avoid,
        )


def test_name_pool_expands_for_large_district_deterministically() -> None:
    cfg = {
        "customers_with_two_accounts_percent": 0,
        "place_name_lists": {
            "given_names": ["Ravi", "Sita"],
            "surnames": ["Kumar", "Rao"],
            "house": ["Green House"],
            "area": ["Main Road"],
            "locality": ["Central Area"],
        },
        "city_of_district": {
            "Test District": "Test City",
        },
    }

    customers_a, _ = _build_customers(
        np.random.default_rng(42),
        cfg,
        "Test District",
        10,
        ["500001"],
        ["BR1"],
        ["Test Branch"],
        list(range(1, 11)),
        set(),
    )
    customers_b, _ = _build_customers(
        np.random.default_rng(42),
        cfg,
        "Test District",
        10,
        ["500001"],
        ["BR1"],
        ["Test Branch"],
        list(range(1, 11)),
        set(),
    )

    names_a = [c["customer name"] for c in customers_a]
    names_b = [c["customer name"] for c in customers_b]
    assert names_a == names_b
    assert len(names_a) == len({n.casefold() for n in names_a}) == 10
    # More than 2x2 base combinations requires deterministic expansion.
    assert any(len(name.split()) >= 3 for name in names_a)


def test_exhausted_name_combinations_raise_clear_error() -> None:
    cfg = {
        "customers_with_two_accounts_percent": 0,
        "place_name_lists": {
            "given_names": ["Ravi"],
            "surnames": ["Kumar"],
            "house": ["Green House"],
            "area": ["Main Road"],
            "locality": ["Central Area"],
        },
        "city_of_district": {
            "Test District": "Test City",
        },
    }

    # 1x1x1 middle-expanded space * 10 suffixes = 10 max combinations.
    with pytest.raises(ValueError, match="only 10 synthetic combinations are available"):
        _build_customers(
            np.random.default_rng(1),
            cfg,
            "Test District",
            11,
            ["500001"],
            ["BR1"],
            ["Test Branch"],
            list(range(1, 12)),
            set(),
        )
