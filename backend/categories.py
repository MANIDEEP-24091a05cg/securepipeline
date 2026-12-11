"""Shared entity-to-category mapping and display styles for backend and frontend."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CategorySpec:
    """Display metadata for a UI entity category."""

    key: str
    label: str
    color: str
    text_color: str = "#0B1120"


CATEGORIES: dict[str, CategorySpec] = {
    "identity": CategorySpec(
        key="identity",
        label="identity",
        color="#38BDF8",  # cyan/sky
    ),
    "financial": CategorySpec(
        key="financial",
        label="financial",
        color="#10B981",  # emerald
    ),
    "secrets": CategorySpec(
        key="secrets",
        label="secrets & infra",
        color="#F59E0B",  # amber
    ),
    "medical": CategorySpec(
        key="medical",
        label="medical",
        color="#F472B6",  # rose/pink
    ),
    "custom": CategorySpec(
        key="custom",
        label="custom/manual",
        color="#A78BFA",  # violet
    ),
    "other": CategorySpec(
        key="other",
        label="other",
        color="#94A3B8",  # slate grey
    ),
}

ENTITY_TO_CATEGORY: dict[str, str] = {
    # Identity
    "PERSON": "identity",
    "EMAIL_ADDRESS": "identity",
    "PHONE_NUMBER": "identity",
    "IN_PHONE": "identity",
    "LOCATION": "identity",
    "DATE_TIME": "identity",
    "AADHAAR": "identity",
    "PAN": "identity",
    "ORGANIZATION": "identity",
    "VEHICLE_REG": "identity",
    "FACE": "identity",
    # Financial
    "AMOUNT": "financial",
    "BANK_ACCOUNT": "financial",
    "IFSC": "financial",
    "GSTIN": "financial",
    "UPI_ID": "financial",
    "CREDIT_CARD": "financial",
    "IBAN_CODE": "financial",
    # Secrets & infra
    "API_KEY": "secrets",
    "SECRET": "secrets",
    "IP_ADDRESS": "secrets",
    "INTERNAL_HOSTNAME": "secrets",
    # Medical
    "MEDICAL_RECORD_NO": "medical",
    "HOSPITAL": "medical",
    # Custom / manual
    "CUSTOM": "custom",
    "MANUAL": "custom",
    "MANUAL_REGION": "custom",
    "QR": "other",
    "BARCODE": "other",
}


def get_category_key(entity_type: str) -> str:
    """Return the canonical category key for an entity type (defaults to 'other')."""
    return ENTITY_TO_CATEGORY.get(entity_type.strip().upper(), "other")


def get_category_spec(entity_type: str) -> CategorySpec:
    """Return the CategorySpec (label and colors) for an entity type."""
    return CATEGORIES[get_category_key(entity_type)]
