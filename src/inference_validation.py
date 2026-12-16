"""Validation for the customer prediction request contract."""

from __future__ import annotations

RANGES = {
    "call_failure": (0, 36),
    "subscription_length": (3, 47),
    "seconds_of_use": (0, 17090),
    "frequency_of_use": (0, 255),
    "frequency_of_sms": (0, 522),
    "distinct_called_numbers": (0, 97),
    "charge_amount": (0, 10),
    "age_group": (1, 5),
    "complains": (0, 1),
    "tariff_plan": (1, 2),
}


def validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("A JSON object is required.")
    unknown = [key for key in record if key not in RANGES]
    if unknown:
        raise ValueError("Unsupported fields: " + ", ".join(sorted(unknown)))
    missing = [key for key in RANGES if key not in record]
    if missing:
        raise ValueError("Missing required features: " + ", ".join(missing))
    clean = {}
    for name, (minimum, maximum) in RANGES.items():
        value = record[name]
        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.")
        if number != int(number):
            raise ValueError(f"{name} must be an integer.")
        number = int(number)
        if number < minimum or number > maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}.")
        clean[name] = number
    return clean
