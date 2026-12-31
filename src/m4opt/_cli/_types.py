"""
Teach Pydantic and Typer to parse Astropy quantities and times.

:class:`astropy.units.Quantity`, :class:`astropy.units.PhysicalType`,
:class:`astropy.units.UnitBase`, and :class:`astropy.time.Time` are third-party
types. We can't add ``__get_pydantic_core_schema__`` directly in their own
class bodies, so it is attached here instead.
"""

from collections.abc import Callable
from typing import Any

from astropy import units as u
from astropy.time import Time
from pydantic_core import core_schema


def pydantic_parser(
    target: type,
) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    """Patch a third-party class with a Pydantic validator."""

    def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def get_core_schema(cls: type, source_type: Any, handler: Any) -> Any:
            return core_schema.no_info_plain_validator_function(func)

        target.__get_pydantic_core_schema__ = classmethod(get_core_schema)  # type: ignore[attr-defined]
        return func

    return decorator


@pydantic_parser(u.Quantity)
def _parse_quantity(value: Any) -> u.Quantity:
    try:
        return u.Quantity(value)
    except TypeError as exc:
        # astropy raises TypeError for values it can't parse at all, but
        # Pydantic only treats ValueError (and AssertionError) as a reportable
        # validation failure, not TypeError.
        raise ValueError(str(exc)) from exc


def _physical_type_core_schema(
    self: u.PhysicalType | u.UnitBase, source_type: Any, handler: Any
) -> Any:
    physical_type = u.get_physical_type(self)

    def _check(value: Any, nxt: core_schema.ValidatorFunctionWrapHandler) -> u.Quantity:
        result: u.Quantity = nxt(value)
        valid = (
            result.unit.is_equivalent(self)
            if isinstance(self, u.UnitBase)
            else u.get_physical_type(result) == physical_type
        )
        if not valid:
            raise ValueError(f"'{value}' cannot be converted to {physical_type}")
        return result

    return core_schema.no_info_wrap_validator_function(_check, handler(source_type))


u.PhysicalType.__get_pydantic_core_schema__ = _physical_type_core_schema  # type: ignore[attr-defined]
u.UnitBase.__get_pydantic_core_schema__ = _physical_type_core_schema  # type: ignore[attr-defined]


@pydantic_parser(Time)
def _parse_time(value: Any) -> Time:
    if isinstance(value, Time):
        return value
    try:
        return Time(value)
    except ValueError:
        raise ValueError(f"'{value}' is not a recognized time") from None
