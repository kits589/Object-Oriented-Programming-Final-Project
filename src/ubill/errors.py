"""Exception hierarchy for the billing and revenue protection system.

The division that matters here is between a reading that can be worked around
and a register that cannot be trusted. A single implausible reading on one
meter in a book of fifty thousand should be estimated or skipped and the
billing run should finish; a meter whose register has failed produces nothing
usable until somebody visits it, and billing it on an estimate month after
month is how an account accumulates a debt that is later written off.

:class:`ReadingFault` and :class:`RegisterDefect` carry that distinction in
the type, so a billing run decides what to do by catching the right class
rather than by reading messages.
"""
from __future__ import annotations


class BillingError(Exception):
    """Base class for every error raised by this package."""

    #: Whether a billing run can continue past this error for other accounts.
    survivable = False


class ReadingFault(BillingError):
    """One reading is wrong or implausible. The run continues without it."""

    survivable = True

    def __init__(self, message: str, *, meter: str | None = None,
                 read_on: object | None = None) -> None:
        super().__init__(message)
        self.meter = meter
        self.read_on = read_on

    def __str__(self) -> str:
        context = ""
        if self.meter:
            context = f" (meter {self.meter}"
            context += f", {self.read_on})" if self.read_on else ")"
        return f"{super().__str__()}{context}"


class ReadingWentBackwards(ReadingFault):
    """A cumulative reading is lower than the one before it.

    Either the register rolled over, which is normal and handled, or the meter
    has been interfered with, which is not.
    """


class ImplausibleConsumption(ReadingFault):
    """Consumption far outside anything the connection could physically draw."""


class ReadingOutOfSequence(ReadingFault):
    """A reading dated before the one that precedes it in the register."""


class MeterNotRead(ReadingFault):
    """No pair of readings covers the billing period.

    Survivable, and deliberately so: on a book of any size some meters are
    missed every cycle. The account goes to the exception register to be
    read or estimated by hand, and the other fifty thousand are still billed.
    """


class RegisterDefect(BillingError):
    """The run cannot continue. Not a fault of one account.

    Reserved for failures that make the whole input untrustworthy — a reading
    file that does not match this book, or so many unbillable accounts that
    the file is evidently the wrong one. A single broken meter is a
    :class:`ReadingFault`; this is the level above that.
    """

    survivable = False

    def __init__(self, message: str, *, meter: str | None = None) -> None:
        super().__init__(message)
        self.meter = meter


class MeterRegisterFailed(RegisterDefect):
    """A meter reporting values no register could hold. Escalate for exchange."""


class TariffError(BillingError):
    """The tariff could not be applied."""


class UnknownBand(TariffError):
    """Consumption fell outside every band the schedule defines."""


class TariffMisconfigured(TariffError):
    """A tariff was constructed with parameters it cannot operate under."""


class CustomerClassMismatch(TariffError):
    """A tariff was applied to a customer of a class it does not serve."""

    def __init__(self, tariff: str, expected: str, actual: str) -> None:
        super().__init__(
            f"{tariff} serves {expected} customers, not {actual}"
        )
        self.tariff, self.expected, self.actual = tariff, expected, actual


class DetectorError(BillingError):
    """An anomaly detector could not score an account."""


class InsufficientHistory(DetectorError):
    """Too few periods to say anything about this account."""

    def __init__(self, required: int, available: int,
                 account: str | None = None) -> None:
        super().__init__(
            f"{required} periods of history are needed, {available} available"
            + (f" for {account}" if account else "")
        )
        self.required, self.available = required, available


class ExceptionRegister:
    """Collects survivable faults so one bad meter does not stop a run.

    Named after the exception register a billing department actually keeps:
    the list of accounts that could not be billed normally this cycle and have
    to be worked by hand before the run is closed.
    """

    def __init__(self, abandon_after: int | None = 1000) -> None:
        if abandon_after is not None and abandon_after < 1:
            raise ValueError("abandon_after must be at least 1 if given")
        self.abandon_after = abandon_after
        self._faults: list[tuple[str, BillingError]] = []

    def record(self, account: str, fault: BillingError) -> None:
        if not fault.survivable:
            raise fault
        self._faults.append((account, fault))
        if (self.abandon_after is not None
                and len(self._faults) >= self.abandon_after):
            raise RegisterDefect(
                f"abandoned the run after {len(self._faults)} unbillable "
                "accounts; the reading file does not look like this book"
            )

    @property
    def faults(self) -> tuple[tuple[str, BillingError], ...]:
        return tuple(self._faults)

    @property
    def accounts(self) -> set[str]:
        return {account for account, _ in self._faults}

    def by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, fault in self._faults:
            name = type(fault).__name__
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> str:
        if not self._faults:
            return "no exceptions"
        parts = (f"{name} x{n}" for name, n in self.by_type().items())
        return (f"{len(self._faults)} exceptions on {len(self.accounts)} "
                f"accounts: " + ", ".join(parts))

    def __len__(self) -> int:
        return len(self._faults)

    def __bool__(self) -> bool:
        return bool(self._faults)

    def __iter__(self):
        return iter(self._faults)

    def __repr__(self) -> str:
        return f"ExceptionRegister({len(self._faults)} faults)"
