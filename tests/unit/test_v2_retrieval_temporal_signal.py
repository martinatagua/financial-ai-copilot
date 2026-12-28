"""What a query asks about time: a question about another moment of the policy is told apart from a
date that only describes data of a file. Only the words of the query are read."""

from datetime import date, timedelta

import pytest

from financial_ai_copilot.retrieval import evaluation
from financial_ai_copilot.retrieval.integrity import CanonicalSources
from financial_ai_copilot.retrieval.temporal import TemporalContext
from financial_ai_copilot.retrieval.temporal_signal import TemporalResolution, read_temporal_signal

CURRENT = TemporalContext.current(evaluation.reference_date())  # 2026-12-18
REQUIRED = TemporalResolution.TEMPORAL_CONTEXT_REQUIRED


AMBIGUOUS = TemporalResolution.AMBIGUOUS


def read(query, temporal=CURRENT, versions=("2.0",), **confirmation):
    return read_temporal_signal(query, temporal, versions, **confirmation)


@pytest.mark.parametrize(
    "query, dates",
    [
        ("¿Qué decía la versión anterior de la política?", ()),
        ("¿Qué plazo fija la política recibida en octubre?", ("--10",)),
        ("¿Cuál es la situación al 01/07/2026?", ("2026-07-01",)),
        ("¿Qué política estaba vigente entonces?", ()),
        ("política de crédito al 01/07/26", ("2026-07-01",)),
        ("reglas vigentes en 07/2026", ("2026-07",)),
        ("¿Cuál era el plazo máximo el 1 de julio?", ("--07-01",)),
        ("¿Qué exigía la política en 2025?", ("2025",)),
        ("¿Cómo era la regla el año pasado?", ("año pasado",)),
        ("Solicitud recibida el 15/10/2026: ¿qué política aplica?", ("2026-10-15",)),
        ("¿Qué regía antes del cambio?", ()),
        ("¿Qué versión se usó para evaluar en 2025?", ("2025",)),
        ("Según la versión 1.0, ¿cuál es el plazo?", ()),
    ],
)
def test_a_question_about_another_time_needs_a_temporal_context(query, dates):
    signal = read(query)

    assert signal.status is REQUIRED
    assert signal.historical_reference and signal.context_required
    assert signal.mentioned_dates == dates
    assert signal.applied == CURRENT  # the query never moves the date


@pytest.mark.parametrize(
    "query, dates",
    [
        (
            "¿Qué costo de ventas muestra el flujo de caja de Quilla en septiembre de 2026?",
            ("2026-09",),
        ),
        ("¿Cuál es el total del patrimonio al 30 de noviembre de 2026?", ("2026-11-30",)),
        ("¿Los estados financieros al 30/09/2026 cumplen la política?", ("2026-09-30",)),
        ("¿Sigue vigente la visita realizada el 10/11/2026?", ("2026-11-10",)),
        ("ventas del ejercicio 2025 y flujo de octubre", ("2025", "--10")),
        ("monto de S/ 90,000 a 24 meses, obligación OBL-0003-01", ()),
        ("plazo máximo de capital de trabajo, versión 2.0", ()),
        ("con la versión 2, ¿cuánto plazo hay?", ()),
    ],
)
def test_a_date_that_describes_data_is_not_a_question_about_the_policy(query, dates):
    signal = read(query)

    assert signal.status is TemporalResolution.NOT_DETECTED
    assert not signal.historical_reference and not signal.context_required
    assert signal.mentioned_dates == dates and signal.policy_dates == ()


def test_the_signal_names_the_dates_and_versions_and_the_applied_context():
    signal = read("¿Qué regía el 1 de julio de 2026 según la versión 1.0?")

    assert signal.status is TemporalResolution.TEMPORAL_CONTEXT_REQUIRED
    assert signal.historical_reference and signal.applied == CURRENT
    assert signal.mentioned_dates == signal.policy_dates == ("2026-07-01",)
    assert signal.data_dates == signal.unclear_dates == signal.confirmed_dates == ()
    assert signal.relative_periods == ()
    assert signal.mentioned_versions == ("1.0",) and signal.cues == ("regia",)
    # What is recorded says how many, never which words of the query.
    assert signal.record() == {
        "status": "TEMPORAL_CONTEXT_REQUIRED",
        "historical_reference": True,
        "context_required": True,
        "counts": {
            "mentioned_dates": 1,
            "policy_dates": 1,
            "data_dates": 0,
            "unclear_dates": 0,
            "confirmed_dates": 0,
            "relative_periods": 0,
            "mentioned_versions": 1,
            "cues": 1,
        },
        "dates_describe_data": False,
        "applied": CURRENT.record(),
    }


def test_naming_the_reference_date_itself_is_answered_by_current():
    signal = read("¿Cuál es la política vigente al 18 de diciembre de 2026?")

    assert signal.status is TemporalResolution.RESOLVED and signal.historical_reference


@pytest.mark.parametrize(
    "query, as_of, versions, expected",
    [
        ("¿Qué regía el 1 de julio de 2026?", "2026-07-01", ("1.0",), "RESOLVED"),
        ("política recibida en julio", "2026-07-15", ("1.0",), "RESOLVED"),
        ("¿Qué decía la versión anterior?", "2026-07-01", ("1.0",), "RESOLVED"),
        ("¿Qué exigía la política en 2025?", "2025-06-30", (), "RESOLVED"),
        ("¿Qué regía el 1 de julio de 2026?", "2026-12-18", ("2.0",), "MISMATCH"),
        ("Según la versión 1.0, ¿cuál es el plazo?", "2026-12-18", ("2.0",), "MISMATCH"),
    ],
)
def test_an_explicit_date_resolves_it_or_is_said_not_to_cover_it(query, as_of, versions, expected):
    replaced = as_of < "2026-11-01"  # 2.0 takes over that day
    signal = read(query, TemporalContext.as_of(as_of), versions, superseded=replaced)

    assert signal.status == expected
    assert signal.context_required == (expected == "MISMATCH")  # no policy answers a mismatch


def test_all_versions_searches_everything_and_chooses_none():
    signal = read(
        "¿Qué decía la versión anterior?",
        TemporalContext.all_versions(evaluation.reference_date()),
        ("1.0", "2.0"),
    )

    assert signal.status is TemporalResolution.ALL_VERSIONS and not signal.context_required


def test_on_dev_only_the_historical_case_names_another_time():
    plan = evaluation.load_temporal_plan()
    found = {}
    for case in evaluation.load_cases("dev"):
        temporal = plan.context_for(case.case_id)
        versions = ("1.0",) if case.case_id == "V2-DEV-008" else ("2.0",)
        signal = read(case.user_query, temporal, versions)
        if signal.historical_reference:
            found[case.case_id] = signal.status.value

    assert found == {"V2-DEV-008": "RESOLVED"}


# --------------------------------------------------------------------------- audit findings


@pytest.mark.parametrize(
    "query, status",
    [
        ("¿Cuánto duraba la visita de campo en julio de 2026?", AMBIGUOUS),
        ("¿Cuántos meses de plazo se permitían en julio de 2026?", AMBIGUOUS),
        ("¿Qué plazo decía la v1.0?", REQUIRED),
        ("¿Qué plazo establecía SYN-POL-CRED 1.0?", REQUIRED),
        ("¿Cuál era el plazo hace seis meses?", AMBIGUOUS),
    ],
)
def test_the_audited_historical_questions_are_not_taken_as_current(query, status):
    signal = read(query)

    assert signal.status is status and signal.context_required


@pytest.mark.parametrize(
    "written",
    [
        "versión 1.0",
        "la v1.0",
        "la v.1.0",
        "la v 1",
        "SYN-POL-CRED 1.0",
        "SYN-POL-CRED/1.0",
        "SYN-POL-CRED v1.0",
        "SYN-POL-CRED, versión 1.0",
        "la política de crédito 1.0",
        "las reglas internas 1.0",
    ],
)
def test_a_version_is_recognised_without_depending_on_one_word(written):
    signal = read(f"¿Qué plazo fija {written}?")

    assert signal.mentioned_versions == ("1.0",) and signal.status is REQUIRED


@pytest.mark.parametrize(
    "query",
    ["plazo de SYN-POL-CRED 2.0", "plazo según la v2.0", "expediente SYN-EXP-0003 v1.0"],
)
def test_the_version_in_force_and_a_version_of_a_file_document_change_nothing(query):
    assert read(query).status is TemporalResolution.NOT_DETECTED


@pytest.mark.parametrize(
    "written",
    ["hace seis meses", "hace 6 meses", "hace un año", "hace dos semanas", "hace 90 días",
     "seis meses atrás", "el año pasado", "el mes anterior"],
)  # fmt: skip
def test_relative_expressions_are_read_as_moments(written):
    signal = read(f"¿Cuál era el plazo {written}?")

    assert signal.mentioned_dates == signal.unclear_dates and len(signal.unclear_dates) == 1
    assert signal.status is AMBIGUOUS


@pytest.mark.parametrize(
    "written, label",
    [
        ("el 01/07/2026", "2026-07-01"),
        ("el 01/07/26", "2026-07-01"),
        ("al 2026-07-01", "2026-07-01"),
        ("el 1 de julio de 2026", "2026-07-01"),
        ("el primero de julio", "--07-01"),
        ("en julio de 2026", "2026-07"),
        ("en julio 2026", "2026-07"),
        ("en 07/2026", "2026-07"),
        ("en julio", "--07"),
    ],
)
def test_dates_in_any_written_form_are_read(written, label):
    signal = read(f"¿Cuántos días valía la visita {written}?")

    assert signal.mentioned_dates == (label,) and signal.status is AMBIGUOUS


@pytest.mark.parametrize(
    "query",
    [
        "¿Qué antigüedad de los estados financieros se aceptaba en julio de 2026?",
        "¿Cuál era la regla de deuda en julio de 2026?",
        "¿Cuántos meses de historial de deuda se revisaban en julio de 2026?",
        "La política de crédito inicia en julio de 2026",
        "¿Qué pasó en 2025?",
        "2027-08-31",
    ],
)
def test_a_date_that_may_be_about_the_policy_is_ambiguous(query):
    assert read(query).status is AMBIGUOUS


@pytest.mark.parametrize(
    "query",
    [
        "La empresa opera desde 2019",
        "La empresa opera desde hace 3 años, ¿cumple la política?",
        "La empresa fue constituida en 2019",
        "¿Cumple la política de crédito un negocio constituido en 2019?",
        "La empresa opera desde 2019, ¿cumple la antigüedad mínima de la política?",
        "El crédito inicia en enero de 2027",
        "¿Qué dice la política sobre un crédito que inicia en enero de 2027?",
        "¿Cuál fue el flujo de caja de septiembre de 2026?",
        "estados financieros registrados en julio de 2026",
        "¿Cuál es la antigüedad mínima de una empresa?",
        "¿Cuál es el plazo máximo para capital de trabajo?",
    ],
)
def test_business_facts_and_current_questions_are_left_as_they_are(query):
    signal = read(query)

    assert signal.status is TemporalResolution.NOT_DETECTED
    assert not signal.context_required and not signal.historical_reference


@pytest.mark.parametrize(
    "query",
    [
        "Solicitud registrada en julio de 2026: ¿cuántos días vale la visita?",
        "¿Y las solicitudes presentadas antes del 1 de noviembre?",
    ],
)
def test_the_reception_date_of_an_application_is_about_the_policy(query):
    assert read(query).status is REQUIRED


@pytest.mark.parametrize(
    "query, as_of",
    [
        ("¿Qué plazo decía la v1.0?", "2026-12-18"),
        ("¿Qué plazo establecía SYN-POL-CRED 1.0?", "2026-12-18"),
        ("¿Qué regía en julio de 2026?", "2026-12-18"),
        ("¿Cuánto duraba la visita según la política de julio de 2026?", "2026-12-18"),
        ("¿Qué decía la versión 2.0?", "2026-07-01"),
    ],
)
def test_an_as_of_date_that_contradicts_the_query_is_a_mismatch(query, as_of):
    temporal = TemporalContext.as_of(as_of)
    versions = ("1.0",) if as_of < "2026-11-01" else ("2.0",)

    signal = read(query, temporal, versions)

    assert signal.status is TemporalResolution.MISMATCH
    assert signal.applied == temporal  # the chosen date stands


def test_the_consumer_resolves_an_ambiguous_date():
    query = "¿Cuánto duraba la visita de campo en julio de 2026?"
    assert read(query).status is AMBIGUOUS

    confirmed = read(query, dates_describe_data=True)
    assert confirmed.status is TemporalResolution.DATA_DATES_CONFIRMED
    assert not confirmed.context_required
    assert confirmed.record()["dates_describe_data"] is True
    assert confirmed.confirmed_dates == confirmed.data_dates == ("2026-07",)
    assert confirmed.unclear_dates == confirmed.policy_dates == ()

    chosen = read(query, TemporalContext.as_of("2026-07-01"), ("1.0",))
    assert chosen.status is TemporalResolution.RESOLVED
    every = read(query, TemporalContext.all_versions(evaluation.reference_date()), ("1.0", "2.0"))
    assert every.status is TemporalResolution.ALL_VERSIONS


@pytest.mark.parametrize(
    "query",
    [
        "¿Qué plazo decía la v1.0?",
        "¿Qué decía la versión anterior?",
        "política recibida en octubre",
    ],
)
def test_a_confirmation_never_overrides_a_plain_historical_question(query):
    assert read(query, dates_describe_data=True).status is REQUIRED


def test_not_detected_is_not_a_proof_that_the_question_is_about_today():
    """The documented limit: the past tense alone, without a date or a version, escapes."""
    signal = read("¿Cuánto duraba la visita de campo?")

    assert signal.status is TemporalResolution.NOT_DETECTED


@pytest.mark.parametrize(
    "query",
    ["¿Qué decía la versión anterior?", "¿Qué fijaba la política antigua?", "¿Y antes del cambio?"],
)
def test_the_previous_version_is_only_answered_by_a_date_of_a_replaced_one(query):
    replaced = read(query, TemporalContext.as_of("2026-07-01"), ("1.0",), superseded=True)
    latest = read(query, TemporalContext.as_of("2026-12-18"), ("2.0",))

    assert replaced.status is TemporalResolution.RESOLVED
    assert latest.status is TemporalResolution.MISMATCH


# --------------------------------------------------------------------------- B1: AS_OF covers

VISIT = "¿Cuánto duraba la visita de campo en julio de 2026?"
ANCHOR = evaluation.reference_date()  # 2026-12-18


def chosen(value: str) -> TemporalContext:
    return TemporalContext.as_of(value, ANCHOR)


def read_as_of(query, value, **confirmation):
    """With the versions that the synthetic policy has on that day."""
    old = value < "2026-11-01"
    versions = () if value < "2026-01-01" else ("1.0",) if old else ("2.0",)
    return read(query, chosen(value), versions, superseded=old and bool(versions), **confirmation)


@pytest.mark.parametrize(
    "as_of, expected",
    [
        ("2025-07-01", "MISMATCH"),  # before the version that the question is about
        ("2026-06-30", "MISMATCH"),
        ("2026-07-01", "RESOLVED"),
        ("2026-07-20", "RESOLVED"),
        ("2026-07-31", "RESOLVED"),
        ("2026-08-01", "MISMATCH"),
        ("2026-12-18", "MISMATCH"),  # after it
    ],
)
def test_a_month_is_covered_by_any_day_of_that_month_and_by_no_other(as_of, expected):
    signal = read_as_of(VISIT, as_of)

    assert signal.status == expected
    assert signal.context_required == (expected == "MISMATCH")
    assert signal.applied.reference_date.isoformat() == as_of  # never moved


@pytest.mark.parametrize(
    "query",
    [VISIT, "¿Cuántos meses de plazo se permitían en julio de 2026?", "¿Qué pasó en 2025?"],
)
def test_an_as_of_date_never_silently_resolves_a_date_it_does_not_cover(query):
    assert read(query).status is AMBIGUOUS
    assert read_as_of(query, "2026-12-18").status is TemporalResolution.MISMATCH

    confirmed = read_as_of(query, "2026-12-18", dates_describe_data=True)
    assert confirmed.status is TemporalResolution.DATA_DATES_CONFIRMED


# --------------------------------------------------------------------------- B2: relative


@pytest.mark.parametrize(
    "written, first, last",
    [
        ("hace seis meses", "2026-06-01", "2026-06-30"),
        ("hace 6 meses", "2026-06-01", "2026-06-30"),
        ("seis meses atrás", "2026-06-01", "2026-06-30"),
        ("hace tres meses", "2026-09-01", "2026-09-30"),
        ("hace 12 meses", "2025-12-01", "2025-12-31"),
        ("hace un mes", "2026-11-01", "2026-11-30"),
        ("el mes pasado", "2026-11-01", "2026-11-30"),
        ("hace un año", "2025-01-01", "2025-12-31"),
        ("el año pasado", "2025-01-01", "2025-12-31"),
        ("hace dos años", "2024-01-01", "2024-12-31"),
        ("hace un trimestre", "2026-07-01", "2026-09-30"),
        ("hace un semestre", "2026-01-01", "2026-06-30"),
        ("hace dos semanas", "2026-11-30", "2026-12-06"),
        ("la semana pasada", "2026-12-07", "2026-12-13"),
        ("hace 90 días", "2026-09-19", "2026-09-19"),
    ],
)
def test_a_relative_expression_is_a_period_counted_from_the_server_date(written, first, last):
    query = f"¿Qué exigía la política {written}?"
    day = timedelta(days=1)

    for value, expected in (
        (date.fromisoformat(first) - day, "MISMATCH"),
        (date.fromisoformat(first), "RESOLVED"),
        (date.fromisoformat(last), "RESOLVED"),
        (date.fromisoformat(last) + day, "MISMATCH"),
    ):
        signal = read(query, chosen(value.isoformat()), superseded=True)
        assert signal.status == expected, value
    assert read(query).status is REQUIRED
    assert [period[1:] for period in read(query).relative_periods] == [(first, last)]


@pytest.mark.parametrize(
    "written",
    ["hace seis meses", "hace tres meses", "hace 8 meses", "hace un año", "el año pasado"],
)
def test_the_current_date_never_answers_a_relative_expression(written):
    query = f"¿Qué exigía la política {written}?"

    assert read(query).status is REQUIRED
    assert read(query, chosen("2026-12-18")).status is TemporalResolution.MISMATCH
    assert read(query, dates_describe_data=True).status is REQUIRED


def test_an_unstated_number_is_any_time_before_the_current_one():
    query = "¿Qué exigía la política hace varios meses?"

    assert read(query, chosen("2026-11-30"), superseded=True).status == "RESOLVED"
    assert read(query, chosen("2026-12-01")).status is TemporalResolution.MISMATCH
    long_ago = "¿Qué regía hace tiempo?"
    assert read(long_ago, chosen("2026-12-17")).status == "RESOLVED"
    assert read(long_ago, chosen("2026-12-18")).status is TemporalResolution.MISMATCH


def test_the_anchor_is_the_date_of_the_server_and_not_the_chosen_one():
    query = "¿Qué exigía la política hace seis meses?"
    later = TemporalContext.as_of("2026-07-01", date(2027, 1, 15))  # June is now July 2026

    assert read(query, later, ("1.0",)).status == "RESOLVED"
    assert read(query, chosen("2026-07-01"), ("1.0",)).status is TemporalResolution.MISMATCH
    assert TemporalContext.current(ANCHOR).anchor_date == ANCHOR
    assert TemporalContext.as_of("2026-07-01").anchor_date == date.today()


def test_a_number_beyond_the_calendar_covers_no_date():
    for query in ("¿Qué regía hace 5000 años?", "¿Qué regía hace 999999999999 días?"):
        assert read(query).status is REQUIRED
        assert read(query, chosen("2026-07-01")).status is TemporalResolution.MISMATCH


# --------------------------------------------------------------------------- B3: each date

POLICY_AND_DATA = [
    "Según la política de julio de 2026, ¿es suficiente el flujo de caja de septiembre de 2026?",
    "Con el flujo de caja de septiembre de 2026, ¿qué plazo máximo fija la política de julio "
    "de 2026?",
    "¿Es suficiente el flujo de caja de septiembre de 2026 según la política de julio de 2026?",
    "¿Qué exigía en julio de 2026 la política para el flujo de caja de septiembre de 2026?",
]


@pytest.mark.parametrize("query", POLICY_AND_DATA)
def test_each_date_keeps_its_own_role_whatever_the_order_of_the_words(query):
    for confirmation in (False, True):
        current = read(query, dates_describe_data=confirmation)
        july = read_as_of(query, "2026-07-01", dates_describe_data=confirmation)
        today = read_as_of(query, "2026-12-18", dates_describe_data=confirmation)

        assert current.policy_dates == ("2026-07",) and current.data_dates == ("2026-09",)
        assert current.status is REQUIRED
        assert july.status is TemporalResolution.RESOLVED  # September is data: not to be covered
        assert today.status is TemporalResolution.MISMATCH


@pytest.mark.parametrize(
    "query",
    [
        "Según la política, ¿cumple el flujo de caja de julio de 2026?",
        "Según la política, ¿el flujo de caja de julio de 2026 cumple?",
        "Flujo de caja de julio de 2026: ¿cumple la política?",
        "Con los datos financieros de julio de 2026, ¿cumple la política?",
        "¿Cumple la regla de deuda el flujo de caja de julio de 2026?",
        "La solicitud con estados financieros registrados en julio de 2026",
        "En julio de 2026, ¿cuál fue el flujo de caja?",
    ],
)
def test_a_financial_date_does_not_ask_for_a_historical_policy(query):
    for temporal in (CURRENT, chosen("2026-12-18")):
        signal = read(query, temporal)

        assert signal.status is TemporalResolution.NOT_DETECTED
        assert signal.data_dates == ("2026-07",) and not signal.policy_dates


@pytest.mark.parametrize(
    "query",
    [
        "Según la política, con los datos de julio de 2026",
        "Con las cifras de julio de 2026, ¿cumple la política?",
        "¿Cuál era la regla de deuda en julio de 2026?",
        "¿Cuál era la regla de deuda de julio de 2026?",
        "¿Cumple la política el flujo de caja de Quilla en julio de 2026?",
    ],
)
def test_an_unknown_date_stays_ambiguous_until_the_consumer_confirms_it(query):
    signal = read(query)
    assert signal.status is AMBIGUOUS and signal.unclear_dates == ("2026-07",)
    assert read_as_of(query, "2026-12-18").status is TemporalResolution.MISMATCH

    confirmed = read(query, dates_describe_data=True)
    assert confirmed.status is TemporalResolution.DATA_DATES_CONFIRMED
    assert confirmed.data_dates == ("2026-07",) and not confirmed.policy_dates


@pytest.mark.parametrize(
    "query",
    [
        "Según la política de julio de 2026, ¿cumple el flujo de caja?",
        "¿Qué datos pedía la política en julio de 2026?",
        "Con los datos, ¿qué fija la política de julio de 2026?",
        "En julio de 2026, según la política, ¿qué plazo se daba?",
    ],
)
def test_a_confirmation_never_turns_a_policy_date_into_data(query):
    for confirmation in (False, True):
        signal = read(query, dates_describe_data=confirmation)

        assert signal.status is REQUIRED and signal.policy_dates == ("2026-07",)
        assert not signal.confirmed_dates


# --------------------------------------------------------------------------- a rule before a comma

AFTER_THE_COMMA = [
    "Según la política, ¿cuántas cuotas se permitían en julio de 2026?",
    "Según la política, ¿qué deuda máxima se aceptaba en julio de 2026?",
    "Según la política, ¿qué estados financieros se necesitaban en julio de 2026?",
    "Según la política, ¿cuál era el tope de cuotas en julio de 2026?",
]


@pytest.mark.parametrize(
    "query",
    [
        *AFTER_THE_COMMA,
        "Según la política, ¿cuántas cuotas había en el mes de julio de 2026?",
        "¿Cuántas cuotas se permitían en julio de 2026, según la política?",
        "Según la política, ¿cumple el flujo de caja de Quilla en julio de 2026?",
    ],
)
def test_a_rule_elsewhere_in_the_sentence_leaves_a_loose_date_unknown(query):
    signal = read(query)

    assert signal.status is AMBIGUOUS and signal.unclear_dates == ("2026-07",)
    assert signal.data_dates == signal.policy_dates == ()
    assert read_as_of(query, "2026-12-18").status is TemporalResolution.MISMATCH
    assert read_as_of(query, "2026-07-01").status is TemporalResolution.RESOLVED
    confirmed = read(query, dates_describe_data=True)
    assert confirmed.status is TemporalResolution.DATA_DATES_CONFIRMED


@pytest.mark.parametrize(
    "query, status, data, policy",
    [
        (
            "Según la política, ¿cumple el flujo de caja de julio de 2026?",
            "NOT_DETECTED",
            ("2026-07",),
            (),
        ),
        ("La empresa opera desde 2019", "NOT_DETECTED", ("2019",), ()),
        (
            "Según la política, ¿califica una empresa que opera desde 2019?",
            "NOT_DETECTED",
            ("2019",),
            (),
        ),
        (
            "Según la política de julio de 2026, ¿cuántas cuotas se permitían?",
            "TEMPORAL_CONTEXT_REQUIRED",
            (),
            ("2026-07",),
        ),
        # Without a word of rules in the sentence, nothing changes.
        ("¿Cuántas cuotas se pagaron en julio de 2026?", "NOT_DETECTED", ("2026-07",), ()),
    ],
)
def test_a_plain_tie_to_data_or_to_the_policy_is_kept(query, status, data, policy):
    signal = read(query)

    assert signal.status == status
    assert signal.data_dates == data and signal.policy_dates == policy


# --------------------------------------------------------------------------- policy identifiers

POLICIES = CanonicalSources().policy_ids()
BY_ID = "Según SYN-POL-CRED, ¿cuántas cuotas se permitían en julio de 2026?"


def named(query, temporal=CURRENT, versions=("2.0",), policy_ids=POLICIES, **options):
    return read(query, temporal, versions, policy_ids=policy_ids, **options)


def test_the_policy_identifiers_come_from_the_catalogue():
    assert {"SYN-POL-CRED"} == POLICIES


def test_a_policy_named_by_its_identifier_is_protected_as_the_policy():
    by_word = named(BY_ID.replace("SYN-POL-CRED", "la política"))
    signal = named(BY_ID)

    assert signal.status is by_word.status is AMBIGUOUS
    assert signal.unclear_dates == by_word.unclear_dates == ("2026-07",)
    assert named(BY_ID, chosen("2026-12-18")).status is TemporalResolution.MISMATCH
    assert named(BY_ID, chosen("2026-07-01"), ("1.0",)).status is TemporalResolution.RESOLVED
    confirmed = named(BY_ID, dates_describe_data=True)
    assert confirmed.status is TemporalResolution.DATA_DATES_CONFIRMED


@pytest.mark.parametrize(
    "written",
    ["SYN-POL-CRED v1.0", "syn-pol-cred 1.0", "SYN-POL-CRED/1.0", "SYN-POL-CRED, versión 1.0"],
)
def test_an_older_version_of_a_named_policy_needs_a_temporal_context(written):
    query = f"¿Qué plazo fija {written}?"

    signal = named(query)

    assert signal.status is REQUIRED and signal.mentioned_versions == ("1.0",)
    assert named(query, chosen("2026-12-18")).status is TemporalResolution.MISMATCH
    # The version named is the one of that date: no other time of the policy is asked about.
    july = named(query, chosen("2026-07-01"), ("1.0",))
    assert july.status is TemporalResolution.NOT_DETECTED and not july.context_required


def test_any_catalogued_identifier_counts_and_no_other_one_does():
    other = BY_ID.replace("SYN-POL-CRED", "MANUAL-RIESGO-01")

    assert named(other, policy_ids=("MANUAL-RIESGO-01",)).status is AMBIGUOUS
    assert named(other).status is TemporalResolution.NOT_DETECTED


@pytest.mark.parametrize("identifier", ["SYN-EXP-0003", "SYN-VIS-0003", "SYN-POL-CRED-ANEXO"])
def test_an_identifier_that_is_not_a_policy_changes_nothing(identifier):
    signal = named(BY_ID.replace("SYN-POL-CRED", identifier))

    assert signal.status is TemporalResolution.NOT_DETECTED
    assert signal.data_dates == ("2026-07",)


@pytest.mark.parametrize(
    "query, date_of_data",
    [
        ("Según SYN-POL-CRED, ¿cumple el flujo de caja de julio de 2026?", "2026-07"),
        ("¿Cumple SYN-POL-CRED el saldo al 30/09/2026?", "2026-09-30"),
        ("Según SYN-POL-CRED, ¿califica una empresa que opera desde 2019?", "2019"),
        (
            "¿Qué costo de ventas muestra el flujo de caja de Quilla en septiembre de 2026?",
            "2026-09",
        ),
    ],
)
def test_financial_dates_stay_data_next_to_a_policy_identifier(query, date_of_data):
    signal = named(query)

    assert signal.status is TemporalResolution.NOT_DETECTED
    assert signal.data_dates == (date_of_data,)


# --------------------------------------------------------------------------- TEST without a plan

WITHOUT_PLAN = [f"V2-TEST-{n:03}" for n in range(1, 51) if n not in (11, 33, 34, 35, 36, 37)]
# Reviewed question by question: these date facts of a file, and CURRENT cannot tell that.
DATED_DATA = {
    "V2-TEST-031": ("2026-11",),
    "V2-TEST-032": ("2025-12-31", "2026-11-30"),
    "V2-TEST-041": ("2026-11",),
}


@pytest.fixture(scope="module")
def questions():
    return {case.case_id: case for case in evaluation.load_cases("test")}


def test_the_questions_without_a_plan_are_the_other_44(questions):
    planned = {c for c in evaluation.load_temporal_plan().cases if c.startswith("V2-TEST-")}

    assert len(WITHOUT_PLAN) == 44 and not planned & set(WITHOUT_PLAN)
    assert planned | set(WITHOUT_PLAN) == set(questions)


@pytest.mark.parametrize("case_id", WITHOUT_PLAN)
def test_a_test_question_without_a_plan_reads_as_reviewed(questions, case_id):
    """The words of the question only: no index, no search, no provider."""
    case = questions[case_id]
    temporal = evaluation.load_temporal_plan().context_for(case_id)

    signal = read_temporal_signal(case.user_query, temporal, ("2.0",), policy_ids=("SYN-POL-CRED",))

    assert (temporal.mode.value, temporal.origin) == ("CURRENT", "BENCHMARK")
    if dates := DATED_DATA.get(case_id):
        assert signal.status is AMBIGUOUS and signal.context_required  # policies withheld
        assert signal.unclear_dates == dates and signal.policy_dates == ()
        assert not any(e.document_id == "SYN-POL-CRED" for e in case.expected_evidence)
    else:
        assert signal.status is TemporalResolution.NOT_DETECTED and not signal.context_required
