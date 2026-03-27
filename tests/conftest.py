"""Shared test fixtures."""

from __future__ import annotations

import pytest
from random import Random

from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.sim.product_generator import generate_product
from productsim.sim.environment import Environment


@pytest.fixture
def product_pair() -> tuple[ProductHidden, ProductBrief]:
    """A deterministic product for testing."""
    return generate_product(seed=42)


@pytest.fixture
def env() -> Environment:
    return Environment()


@pytest.fixture
def rng() -> Random:
    return Random(42)
