"""One record per provider call, and the only rules that turn records into billing figures.

An external adapter opens a record when it is asked for a call and marks it sent just before it
hands the request to the SDK. Whoever observes the calls keeps those records and derives every
figure, partial or final, with ``totals``. Nothing is estimated: without the units that say what
the operation consumed, the bill of a sent call is unknown, and a zero that the provider reports
is a known bill. In-process (simulated) providers make no call.

A record counts one logical call of the program, not the HTTP attempts the SDK made for it.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

# REFUSED: stopped here, nothing was sent. IN_FLIGHT: sent, and no outcome is known (also what
# stays if the process dies). INTERRUPTED: sent, and the program stopped waiting.
REFUSED, IN_FLIGHT, SUCCEEDED, FAILED, INTERRUPTED = (
    "REFUSED",
    "IN_FLIGHT",
    "SUCCEEDED",
    "FAILED",
    "INTERRUPTED",
)

# The units that say what an operation consumed: one of them is enough. Cohere describes Rerank as
# billed by search in one page and by token in another, so either count determines it.
DETERMINING_UNITS = {"embed": ("input_tokens",), "rerank": ("search_units", "input_tokens")}


class UnknownBillingError(RuntimeError):
    """A call succeeded and what it consumed cannot be determined: nothing more may be sent."""


class CallLimitError(RuntimeError):
    """A call beyond those that the work in progress makes. It was not sent."""


@dataclass
class ProviderCall:
    """No text of a query or a document, and no message of an error: only its class."""

    operation: str  # embed | rerank
    status: str = REFUSED
    sent: bool = False  # handed to the SDK: whether it reached the provider may be unknown
    responded: bool | None = False  # None: not known
    billed_units: dict[str, float] = field(default_factory=dict)  # as reported
    error: str | None = None
    http_status: int | None = None
    sent_at: str | None = None  # UTC, when the request was handed to the SDK
    answered_at: str | None = None  # UTC, when an answer was seen
    response_id: str | None = None  # as the provider gave it: never made up
    units_unreadable: bool = False  # it reported something that is not a count of units

    @property
    def billing_determined(self) -> bool:
        return any(unit in self.billed_units for unit in DETERMINING_UNITS[self.operation])

    def record(self) -> dict[str, Any]:
        return {**asdict(self), "billing_reported": self.billing_determined}


Observer = Callable[[ProviderCall], None]
_observer: ContextVar[Observer | None] = ContextVar("provider_call_observer", default=None)


def _now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def observing(observer: Observer) -> Iterator[None]:
    """``observer`` receives each call of this context when it is sent and when it ends."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


class OpenCall:
    """What an adapter tells about the call it is making."""

    def __init__(self, operation: str) -> None:
        self.call = ProviderCall(operation)
        self._observer = _observer.get()

    def notify(self) -> None:
        if self._observer:
            self._observer(self.call)

    def send(self) -> None:
        """Just before the request. If the observer cannot record it, nothing is sent."""
        call = self.call
        call.status, call.sent, call.responded = IN_FLIGHT, True, None
        call.sent_at = _now()
        try:
            self.notify()
        except BaseException:
            call.status, call.sent, call.responded = REFUSED, False, False
            call.sent_at = None
            raise

    def answered(
        self,
        billed_units: Mapping[str, float],
        *,
        unreadable: bool = False,
        response_id: str | None = None,
        http_status: int | None = None,
    ) -> None:
        call = self.call
        call.responded, call.answered_at = True, _now()
        call.billed_units = dict(billed_units)
        call.units_unreadable = unreadable
        call.response_id, call.http_status = response_id, http_status


@contextmanager
def provider_call(operation: str) -> Iterator[OpenCall]:
    """Wraps a call from its local checks to the validation of the answer."""
    opened = OpenCall(operation)
    call = opened.call
    try:
        yield opened
    except BaseException as exc:
        call.error = call.error or type(exc).__name__
        if not call.sent:
            call.status = REFUSED
        elif isinstance(exc, Exception):
            call.status, call.responded = FAILED, bool(call.responded)
        else:
            call.status = INTERRUPTED
        if isinstance(exc, Exception):
            opened.notify()
        else:
            with suppress(Exception):  # the interrupt is what must be seen
                opened.notify()
        raise
    call.status = SUCCEEDED
    opened.notify()


def totals(calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The four figures, from call records. Every sent call is either of reported or of unknown
    billing; one that failed is also a provider error. A refused call is none of them."""
    sent = [call for call in calls if call["sent"]]
    units: dict[str, dict[str, float]] = {}
    for call in sent:
        for unit, value in call["billed_units"].items():
            of_operation = units.setdefault(call["operation"], {})
            of_operation[unit] = of_operation.get(unit, 0) + value
    reported = sum(call["billing_reported"] for call in sent)
    return {
        "calls_with_reported_billing": reported,
        "calls_with_unknown_billing": len(sent) - reported,
        "provider_errors": sum(call["status"] == FAILED for call in sent),
        "billed_units": units,
    }
