from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator
from dataclasses import dataclass

import betterproto
import pytest
from grpclib.const import Status
from grpclib.exceptions import GRPCError
from grpclib.testing import ChannelFor
from tendermate_shared.grpc.tendermate.agent.v1 import (
    AnalysisRecord,
    MatchResult,
    OnboardResult,
    OnboardSiteEvent,
    OnboardSiteRequest,
    OnboardStep,
    Product,
    SearchRequest,
    SearchServiceBase,
    SearchServiceStub,
    Site,
    UnitConversion,
)


def _numbers(message: type[betterproto.Message]) -> dict[str, int]:
    return {
        f.name: f.metadata["betterproto"].number
        for f in dataclasses.fields(message)  # type: ignore[arg-type]
    }


def test_sale_terms_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        price_unit="м",
        order_multiple=100.0,
        unit_conversions=[UnitConversion(name="км", multiplier=1000.0, source="site")],
        ai_analyses=[
            AnalysisRecord(
                candidate_url="u",
                price_unit="упак",
                order_multiple=1.0,
                unit_conversions=[UnitConversion(name="шт", multiplier=0.01, source="name")],
            )
        ],
    )
    got = MatchResult().parse(bytes(sent))
    assert (got.price_unit, got.order_multiple) == ("м", 100.0)
    assert got.unit_conversions[0] == UnitConversion(name="км", multiplier=1000.0, source="site")
    record = got.ai_analyses[0]
    assert (record.price_unit, record.order_multiple) == ("упак", 1.0)
    assert record.unit_conversions[0].multiplier == 0.01  # double: exact, unlike the float prices


def test_message_without_terms_reads_as_unknown() -> None:
    got = MatchResult().parse(bytes(MatchResult(product_id="p1", price=1.5)))
    assert (got.price_unit, got.order_multiple, got.unit_conversions) == ("", 0.0, [])


def test_match_result_field_numbers() -> None:
    # The backend and the agent are released separately: a number must never change.
    assert _numbers(MatchResult) == {
        "product_id": 1,
        "matched": 2,
        "url": 3,
        "name": 4,
        "price": 5,
        "sku": 6,
        "confidence": 7,
        "ai_reasoning": 8,
        "ai_analyses": 9,
        "category": 10,
        "error": 11,
        "price_unit": 12,
        "order_multiple": 13,
        "unit_conversions": 14,
        "site_id": 15,
        "site_error": 16,
        "key_parameters": 17,
        "error_code": 18,
    }


def test_new_site_fields_numbers() -> None:
    assert _numbers(Site) == {"site_id": 1, "domain": 2, "name": 3, "adapter_json": 4}
    assert _numbers(SearchRequest)["sites"] == 3
    assert _numbers(Product)["site_ids"] == 6
    assert _numbers(OnboardSiteRequest) == {
        "onboarding_id": 1,
        "domain": 2,
        "start_url": 3,
        "probe_queries": 4,
        "previous_adapter_json": 5,
    }
    assert _numbers(OnboardStep) == {"step": 1, "message": 2}
    assert _numbers(OnboardResult) == {"status": 1, "adapter_json": 2, "kind": 3, "report": 4}
    assert _numbers(OnboardSiteEvent) == {"step": 1, "result": 2}


def test_request_with_sites_round_trip() -> None:
    sent = SearchRequest(
        job_id="j1",
        products=[Product(id="p1", name="Кабель", site_ids=["s2"])],
        sites=[Site(site_id="s2", domain="example.com", name="Пример", adapter_json="{}")],
    )
    got = SearchRequest().parse(bytes(sent))
    assert got.products[0].site_ids == ["s2"]
    assert got.sites[0] == Site(
        site_id="s2", domain="example.com", name="Пример", adapter_json="{}"
    )


def test_site_error_round_trip() -> None:
    sent = MatchResult(product_id="p1", error=True, site_id="s2", site_error="blocked")
    got = MatchResult().parse(bytes(sent))
    assert (got.error, got.site_id, got.site_error) == (True, "s2", "blocked")


def test_onboard_event_is_a_oneof() -> None:
    sent = OnboardStep(step="probe", message="home_open")
    step = OnboardSiteEvent().parse(bytes(OnboardSiteEvent(step=sent)))
    assert betterproto.which_one_of(step, "event") == ("step", sent)
    report = '[{"code": "search_found", "params": {"count": 12}}]'
    done = OnboardResult(status="ok", adapter_json="{}", kind="url_template", report=report)
    result = OnboardSiteEvent().parse(bytes(OnboardSiteEvent(result=done)))
    assert betterproto.which_one_of(result, "event") == ("result", done)


class _Agent(SearchServiceBase):
    async def onboard_site(
        self, onboard_site_request: OnboardSiteRequest
    ) -> AsyncIterator[OnboardSiteEvent]:
        yield OnboardSiteEvent(step=OnboardStep(step="probe", message="home_open"))
        yield OnboardSiteEvent(
            result=OnboardResult(status="blocked", report='[{"code": "blocked"}]')
        )


async def test_onboard_site_streams_over_grpc() -> None:
    async with ChannelFor([_Agent()]) as channel:
        events = [
            event
            async for event in SearchServiceStub(channel).onboard_site(
                OnboardSiteRequest(domain="example.com", start_url="https://example.com/")
            )
        ]
    assert [betterproto.which_one_of(e, "event")[0] for e in events] == ["step", "result"]
    assert events[0].step.message == "home_open"
    assert events[1].result.status == "blocked"


async def test_onboard_site_is_unimplemented_by_default() -> None:
    async with ChannelFor([SearchServiceBase()]) as channel:
        with pytest.raises(GRPCError) as err:
            async for _ in SearchServiceStub(channel).onboard_site(OnboardSiteRequest()):
                pass
    assert err.value.status is Status.UNIMPLEMENTED


# ─── Candidate specs and tender key parameters (tender-apply T1) ─────────────


def test_candidate_specs_field_numbers() -> None:
    # The backend and the agent are released separately: a number must never change.
    assert _numbers(AnalysisRecord)["specs"] == 13
    assert _numbers(MatchResult)["key_parameters"] == 17


def test_candidate_specs_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        key_parameters={"Номинальный ток": "16 А", "Число полюсов": "3"},
        ai_analyses=[
            AnalysisRecord(candidate_url="u", specs={"Номинальный ток": "16 А", "Страна": "Китай"})
        ],
    )
    got = MatchResult().parse(bytes(sent))
    assert list(got.key_parameters.items()) == [("Номинальный ток", "16 А"), ("Число полюсов", "3")]
    assert got.ai_analyses[0].specs == {"Номинальный ток": "16 А", "Страна": "Китай"}


# The v0.5.x shapes of the stream messages, as a consumer built before T1 sees them. Module level:
# betterproto resolves the type hints of nested messages through the module namespace.


@dataclass(eq=False, repr=False)
class _V05UnitConversion(betterproto.Message):
    name: str = betterproto.string_field(1)
    multiplier: float = betterproto.double_field(2)
    source: str = betterproto.string_field(3)


@dataclass(eq=False, repr=False)
class _V05AnalysisRecord(betterproto.Message):
    candidate_url: str = betterproto.string_field(1)
    candidate_name: str = betterproto.string_field(2)
    matched: bool = betterproto.bool_field(3)
    confidence: float = betterproto.float_field(4)
    reason: str = betterproto.string_field(5)
    identifier_match: bool = betterproto.bool_field(6)
    validation_score: float | None = betterproto.float_field(7, optional=True)
    price: float = betterproto.float_field(8)
    sku: str = betterproto.string_field(9)
    price_unit: str = betterproto.string_field(10)
    order_multiple: float = betterproto.double_field(11)
    unit_conversions: list[_V05UnitConversion] = betterproto.message_field(12)  # noqa: RUF009


@dataclass(eq=False, repr=False)
class _V05MatchResult(betterproto.Message):
    product_id: str = betterproto.string_field(1)
    matched: bool = betterproto.bool_field(2)
    etm_url: str = betterproto.string_field(3)
    etm_name: str = betterproto.string_field(4)
    etm_price: float = betterproto.float_field(5)
    etm_sku: str = betterproto.string_field(6)
    confidence: float = betterproto.float_field(7)
    ai_reasoning: str = betterproto.string_field(8)
    ai_analyses: list[_V05AnalysisRecord] = betterproto.message_field(9)  # noqa: RUF009
    category: str = betterproto.string_field(10)
    error: bool = betterproto.bool_field(11)
    etm_price_unit: str = betterproto.string_field(12)
    etm_order_multiple: float = betterproto.double_field(13)
    etm_unit_conversions: list[_V05UnitConversion] = betterproto.message_field(14)  # noqa: RUF009


def test_v05_consumer_reads_a_new_message() -> None:
    """A backend still on v0.5.x keeps every field it knows; the new ones are skipped."""
    sent = MatchResult(
        product_id="p1",
        matched=True,
        url="u",
        price_unit="м",
        unit_conversions=[UnitConversion(name="км", multiplier=1000.0, source="site")],
        key_parameters={"Ток": "16 А"},
        ai_analyses=[
            AnalysisRecord(
                candidate_url="c", validation_score=0.5, specs={"Ток": "16 А"}, price_unit="упак"
            )
        ],
    )
    old = _V05MatchResult().parse(bytes(sent))
    assert (old.product_id, old.matched, old.etm_url, old.etm_price_unit) == ("p1", True, "u", "м")
    assert old.etm_unit_conversions[0].multiplier == 1000.0
    record = old.ai_analyses[0]
    assert (record.candidate_url, record.price_unit) == ("c", "упак")
    assert record.validation_score == pytest.approx(0.5)


def test_new_consumer_reads_a_v05_message_as_empty() -> None:
    """An agent still on v0.5.x sends none of the new fields: they read as empty maps."""
    raw = bytes(
        _V05MatchResult(product_id="p1", ai_analyses=[_V05AnalysisRecord(candidate_url="c")])
    )
    got = MatchResult().parse(raw)
    assert got.key_parameters == {}
    assert got.ai_analyses[0].candidate_url == "c"
    assert got.ai_analyses[0].specs == {}


# ─── Site failure code (proxy unavailable) ───────────────────────────────────


def test_site_error_field_number_and_round_trip() -> None:
    assert _numbers(MatchResult)["site_error"] == 16
    sent = MatchResult(product_id="p1", error=True, site_error="proxy_unavailable")
    got = MatchResult().parse(bytes(sent))
    assert (got.error, got.site_error) == (True, "proxy_unavailable")
    assert MatchResult().parse(bytes(MatchResult(product_id="p1"))).site_error == ""


# ─── Candidate origin (structured page data, no spec names) ──────────────────


def test_candidate_origin_field_numbers() -> None:
    # 14 stays free for per-parameter verdicts (tender-apply plan §7).
    numbers = _numbers(AnalysisRecord)
    assert (numbers["country_code"], numbers["trademark"]) == (15, 16)
    assert 14 not in numbers.values()


def test_candidate_origin_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        ai_analyses=[AnalysisRecord(candidate_url="c", country_code="CN", trademark="EKF")],
    )
    record = MatchResult().parse(bytes(sent)).ai_analyses[0]
    assert (record.country_code, record.trademark) == ("CN", "EKF")


def test_older_agent_sends_no_origin() -> None:
    """A record built before the origin fields reads as unknown: "" for both."""
    raw = bytes(
        _V05MatchResult(product_id="p1", ai_analyses=[_V05AnalysisRecord(candidate_url="c")])
    )
    record = MatchResult().parse(raw).ai_analyses[0]
    assert (record.country_code, record.trademark) == ("", "")


# ─── Why a product was not evaluated (TEN-164) ────────────────────────────────


def test_error_code_field() -> None:
    assert _numbers(MatchResult)["error_code"] == 18
    sent = MatchResult(product_id="p1", error=True, error_code="llm_failed")
    assert MatchResult().parse(bytes(sent)).error_code == "llm_failed"
    # An agent released before the field.
    assert MatchResult().parse(bytes(MatchResult(product_id="p1", error=True))).error_code == ""
