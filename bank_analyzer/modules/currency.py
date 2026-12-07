"""Statements in foreign currencies: find the currency, convert amounts to AMD.

Classes:
    CurrencyDetector     - finds the account currency of one statement
    CbaRateSource        - official daily rates of the Central Bank of Armenia
    CurrencyApiClient    - latest rates from currencyapi.com, for currencies
                           the CBA doesn't quote
    RateStore            - the saved snapshots in data/exchange_rates.json
    ExchangeRateService  - decides what to download and what to keep
    CurrencyConverter    - converts ``amount`` to AMD on import, keeps the
                           original values, and converts AMD to any supported
                           currency for display and export

Rates are stored as "units of a currency per 1 USD" (the CBA's AMD prices are
turned into that form), so ``amd = amount / rate[cur] * rate["AMD"]``.

Each transaction is converted at the CBA rate of its own day. Saturday and
Sunday use Friday's rates, and a holiday the previous working day's. Every
CBA day is downloaded once and saved. currencyapi is asked (at most every
``CURRENCY_REFRESH_DAYS`` days, default 3) only for a currency the CBA has no
rate for, or when no CBA rate could be downloaded at all.

Check the CBA service from the bank_analyzer folder:
    python -m modules.currency 2026-12-06
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

BASE_CURRENCY = "AMD"
# AED = UAE dirham (Dubai), CNY = Chinese yuan
SUPPORTED_CURRENCIES: tuple[str, ...] = ("AMD", "USD", "EUR", "RUB", "GBP", "GEL", "AED", "CNY")
DEFAULT_RATES_PATH = Path(__file__).resolve().parent.parent / "data" / "exchange_rates.json"
API_URL = "https://api.currencyapi.com/v3/latest"
CBA_URL = "https://api.cba.am/exchangerates.asmx"
CBA_NAMESPACE = "http://www.cba.am/"
# A CBA day that failed is asked again after this, not on every Streamlit rerun.
CBA_RETRY_AFTER = timedelta(minutes=10)
# CBA days downloaded per conversion (about three months); the rest follow on
# the next upload or page reload. A few at a time, to be polite to the service.
MAX_CBA_REQUESTS = 70
CBA_WORKERS = 4

DEFAULT_REFRESH_DAYS = 3.0
# After a failed download, wait this long before trying again
# when the saved rates already cover what is needed. When a needed currency is
# missing, try again sooner, but not on every Streamlit rerun.
RETRY_AFTER = timedelta(hours=6)
RETRY_MISSING_AFTER = timedelta(minutes=5)


# Reading a currency out of text
_CODES = r"AMD|USD|EUR|RUB|RUR|GBP|GEL|AED|CNY|RMB"
_ALIASES = {"RUR": "RUB", "RMB": "CNY"}
_CODE = re.compile(rf"(?<![A-Za-z])({_CODES})(?![A-Za-z])", re.IGNORECASE)
_NAMES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"դրամ|֏|драм", re.IGNORECASE), "AMD"),
    (re.compile(r"\$|դոլար|доллар|dollar", re.IGNORECASE), "USD"),
    (re.compile(r"€|եվրո|евро|euro", re.IGNORECASE), "EUR"),
    (re.compile(r"₽|ռուբլի|рубл|ruble|rouble", re.IGNORECASE), "RUB"),
    (re.compile(r"£|ֆունտ|фунт|pound", re.IGNORECASE), "GBP"),
    (re.compile(r"₾|լարի|лари|lari", re.IGNORECASE), "GEL"),
    (re.compile(r"د\.?إ|դիրհամ|дирхам|dirham", re.IGNORECASE), "AED"),
    (re.compile(r"¥|元|յուան|юан|yuan|renminbi", re.IGNORECASE), "CNY"),
)
_SYMBOLS = r"֏|\$|€|₽|£|₾|¥"
_AMOUNT_SUFFIX = re.compile(
    rf"(?:(?<![A-Za-z])({_CODES})|({_SYMBOLS}))\s*$", re.IGNORECASE
)
_AMOUNT_PREFIX = re.compile(rf"^\s*[+\-]?\s*({_SYMBOLS})")
_HEADING_CODE = re.compile(rf"\(\s*({_CODES})\s*\)", re.IGNORECASE)

# "Account currency: USD" and the same in Armenian / Russian. Anchored to the
# start of a cell, so a column title like "Գործարքի գումար քարտի արժույթով"
# (amount in card currency) is not taken for a label.
ACCOUNT_LABEL = re.compile(
    r"^\s*(?:հաշվի\s+արժույթ|քարտի\s+արժույթ|account\s+currency|валюта\s+(?:сч[её]та|карты))"
    r"[\s:`'՝,.\-]*",
    re.IGNORECASE,
)
GENERIC_LABEL = re.compile(r"^\s*(?:արժույթ|currency|валюта)(?!\w)[\s:`'՝,.\-]*", re.IGNORECASE)


def parse_currency(text: Any) -> Optional[str]:
    """'USD', 'ՀՀ դրամ', '€' ... -> ISO code, or None."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    value = str(text).strip()
    if not value:
        return None
    match = _CODE.search(value)
    if match:
        code = match.group(1).upper()
        return _ALIASES.get(code, code)
    for pattern, code in _NAMES:
        if pattern.search(value):
            return code
    return None


def amount_currency(value: Any) -> Optional[str]:
    """Currency written next to an amount: '-300.00 AMD', '$12.50' ..."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value)
    match = _AMOUNT_SUFFIX.search(text) or _AMOUNT_PREFIX.search(text)
    if not match:
        return None
    return parse_currency(next(g for g in match.groups() if g))


# Detection
@dataclass(frozen=True)
class DetectedCurrency:
    code: str
    source: str  # "header", "amounts", "column" or "default"


class CurrencyDetector:
    """Finds the account currency of a statement.

    Order: the header block above the table ("Հաշվի արժույթ` USD"), then a code
    written next to the amounts, then a currency column with one single value,
    then AMD. The per-row "Արժույթ" column in Ameriabank xlsx files is the
    currency of each purchase, not of the account, so it comes late and only
    counts when every row has the same value.
    """

    def __init__(self, default: str = BASE_CURRENCY) -> None:
        self.default = default

    def detect(
        self,
        table: pd.DataFrame,
        amount_columns: Sequence[Any] = (),
        preamble: Optional[Sequence[Sequence[str]]] = None,
    ) -> DetectedCurrency:
        rows = [list(r) for r in (preamble if preamble is not None else table.attrs.get("preamble", []))]
        code = self.from_preamble(rows)
        if code:
            return DetectedCurrency(code, "header")
        code = self.from_amounts(table, amount_columns)
        if code:
            return DetectedCurrency(code, "amounts")
        code = self.from_currency_column(table)
        if code:
            return DetectedCurrency(code, "column")
        return DetectedCurrency(self.default, "default")

    def from_preamble(self, rows: list[list[str]]) -> Optional[str]:
        for label in (ACCOUNT_LABEL, GENERIC_LABEL):
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    match = label.match(str(cell))
                    if not match:
                        continue
                    code = parse_currency(str(cell)[match.end():]) or self._neighbour(rows, r, c)
                    if code:
                        return code
        # Summary headings such as "ԳՈՐԾԱՐՔՆԵՐԻ ԱՄՓՈՓ ՏԵՂԵԿԱՏՎՈՒԹՅՈՒՆ (USD)"
        for row in rows:
            for cell in row:
                match = _HEADING_CODE.search(str(cell))
                if match:
                    return parse_currency(match.group(1))
        # Totals and balances: "Ընդհանուր ելքեր 123,456.00 AMD" (Ameria PDF)
        codes = [
            amount_currency(cell)
            for row in rows
            for cell in row
            if re.search(r"\d", str(cell))
        ]
        codes = [c for c in codes if c]
        if codes:
            return max(set(codes), key=codes.count)
        return None

    @staticmethod
    def _neighbour(rows: list[list[str]], r: int, c: int) -> Optional[str]:
        """Value of a label: the next filled cell to the right, else the cell below."""
        right = next((v for v in rows[r][c + 1:] if str(v).strip()), None)
        code = parse_currency(right)
        if code:
            return code
        if r + 1 < len(rows) and c < len(rows[r + 1]):
            return parse_currency(rows[r + 1][c])
        return None

    @staticmethod
    def from_amounts(table: pd.DataFrame, columns: Sequence[Any]) -> Optional[str]:
        for col in columns:
            if col not in table.columns:
                continue
            codes = table[col].map(amount_currency).dropna()
            if not codes.empty:
                return str(codes.mode().iloc[0])
        return None

    @staticmethod
    def from_currency_column(table: pd.DataFrame) -> Optional[str]:
        for col in table.columns:
            if not (GENERIC_LABEL.match(str(col)) or ACCOUNT_LABEL.match(str(col))):
                continue
            codes = set(table[col].map(parse_currency).dropna())
            if len(codes) == 1:
                return codes.pop()
        return None


# Rates
class RateSourceError(Exception):
    """The rates could not be downloaded (no key, network, bad answer)."""


class RatesUnavailableError(Exception):
    """A statement needs a currency we have no rate for, and none could be fetched."""

    def __init__(self, currency: str) -> None:
        super().__init__(f"No exchange rate for {currency}")
        self.currency = currency


SOURCE_CBA = "cba"
SOURCE_API = "currencyapi"


def business_day(day: date) -> date:
    """The day whose CBA rates apply: Saturday and Sunday use Friday's."""
    return day - timedelta(days=max(0, day.weekday() - 4))


@dataclass(frozen=True)
class RateSnapshot:
    """Rates of one day, as units of each currency per 1 USD.

    ``source`` is ``"cba"`` or ``"currencyapi"``. For CBA rates ``day`` is the
    business day they were asked for and ``published`` the date the CBA gave
    them for. The two differ on a holiday, when the CBA answers with the
    previous working day's rates.
    """

    day: date
    rates: dict[str, float]
    source: str = SOURCE_API
    published: Optional[date] = None

    @property
    def rate_date(self) -> date:
        """The date shown to the user."""
        return self.published or self.day

    def has(self, currency: str) -> bool:
        return currency in self.rates and BASE_CURRENCY in self.rates

    def amd_price(self, currency: str) -> float:
        """How many AMD one unit of ``currency`` costs."""
        return self.rates[BASE_CURRENCY] / self.rates[currency]

    def to_amd(self, amount: float, currency: str) -> float:
        return amount * self.amd_price(currency)

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"date": self.day.isoformat(), "source": self.source}
        if self.published and self.published != self.day:
            data["published"] = self.published.isoformat()
        data["rates"] = self.rates
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RateSnapshot":
        published = data.get("published")
        return cls(
            date.fromisoformat(str(data["date"])),
            {str(k): float(v) for k, v in data["rates"].items()},
            str(data.get("source", SOURCE_API)),  # files written before CBA support
            date.fromisoformat(str(published)) if published else None,
        )


@dataclass
class RateFile:
    snapshots: list[RateSnapshot] = field(default_factory=list)
    last_checked: Optional[datetime] = None  # currencyapi only
    last_attempt: Optional[datetime] = None
    last_failed: Optional[datetime] = None  # set by a failed download, cleared by a good one

    def of(self, source: str) -> list[RateSnapshot]:
        return [s for s in self.snapshots if s.source == source]

    def put(self, snap: RateSnapshot) -> None:
        """Add ``snap``, replacing the one of the same source and day."""
        self.snapshots = [
            s for s in self.snapshots if not (s.source == snap.source and s.day == snap.day)
        ]
        self.snapshots.append(snap)
        self.snapshots.sort(key=lambda s: (s.day, s.source))


class RateStore:
    """Snapshots kept in a small JSON file (lost on Streamlit Cloud restarts, which is fine)."""

    def __init__(self, path: str | Path = DEFAULT_RATES_PATH) -> None:
        self.path = Path(path)

    def load(self) -> RateFile:
        if not self.path.exists():
            return RateFile()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return RateFile(
                snapshots=sorted(
                    (RateSnapshot.from_json(s) for s in data.get("snapshots", [])),
                    key=lambda s: (s.day, s.source),
                ),
                last_checked=self._time(data.get("last_checked")),
                last_attempt=self._time(data.get("last_attempt")),
                last_failed=self._time(data.get("last_failed")),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring broken rates file %s: %s", self.path, exc)
            return RateFile()

    def save(self, file: RateFile) -> None:
        data = {
            "base": "USD",
            "last_checked": file.last_checked.isoformat(timespec="seconds") if file.last_checked else None,
            "last_attempt": file.last_attempt.isoformat(timespec="seconds") if file.last_attempt else None,
            "last_failed": file.last_failed.isoformat(timespec="seconds") if file.last_failed else None,
            "snapshots": [s.to_json() for s in file.snapshots],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:  # a read-only disk must not break the upload
            logger.warning("Could not save rates to %s: %s", self.path, exc)

    @staticmethod
    def _time(value: Any) -> Optional[datetime]:
        return datetime.fromisoformat(value) if value else None


class RateSource(Protocol):
    def latest(self) -> RateSnapshot: ...


class DailyRateSource(Protocol):
    def rates_on(self, day: date) -> RateSnapshot: ...


class CbaRateSource:
    """Official rates of the Central Bank of Armenia (SOAP, no key needed).

    ``ExchangeRatesByDate`` gives every rate of one day as AMD per ``Amount``
    units (JPY, for example, is quoted per 10). They are turned into the same
    "units per 1 USD" form the currencyapi snapshots use, so one conversion
    routine serves both.
    """

    def __init__(
        self,
        url: str = CBA_URL,
        currencies: Sequence[str] = SUPPORTED_CURRENCIES,
        timeout: float = 10.0,
    ) -> None:
        self.url = url
        self.currencies = tuple(currencies)
        self.timeout = timeout

    def rates_on(self, day: date) -> RateSnapshot:
        """Rates for ``day``; a day without rates (a holiday) gets the previous ones."""
        asked = day
        for _ in range(10):  # the longest Armenian holiday break is shorter
            published, rates, previous = self.parse(self._request(asked))
            if rates:
                return RateSnapshot(day, rates, SOURCE_CBA, published or asked)
            asked = previous if previous and previous < asked else asked - timedelta(days=1)
        raise RateSourceError(f"CBA has no rates on or before {day}")

    def _request(self, day: date) -> bytes:
        body = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<soap:Envelope xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
            'xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
            'xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">'
            "<soap:Body>"
            f'<ExchangeRatesByDate xmlns="{CBA_NAMESPACE}">'
            f"<date>{day.isoformat()}T00:00:00</date>"
            "</ExchangeRatesByDate>"
            "</soap:Body></soap:Envelope>"
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "text/xml; charset=utf-8",
                "SOAPAction": f'"{CBA_NAMESPACE}ExchangeRatesByDate"',
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise RateSourceError(f"CBA answered HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RateSourceError(f"CBA is not reachable: {getattr(exc, 'reason', exc)}") from None

    def parse(self, xml: bytes) -> tuple[Optional[date], dict[str, float], Optional[date]]:
        """``(CurrentDate, rates per 1 USD, PreviousAvailableDate)`` of one answer.

        Elements are matched by their local name, so the namespaces of the
        SOAP envelope don't matter.
        """
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            raise RateSourceError("CBA sent something that is not XML") from None

        def name(el: ET.Element) -> str:
            return el.tag.rsplit("}", 1)[-1]

        def text_of(parent: ET.Element, child: str) -> str:
            for el in parent:
                if name(el) == child:
                    return (el.text or "").strip()
            return ""

        if any(name(el) == "Fault" for el in root.iter()):
            raise RateSourceError("CBA answered with a SOAP fault")
        result = next((el for el in root.iter() if name(el).endswith("Result")), root)

        amd_per_unit: dict[str, float] = {}
        for el in root.iter():
            if name(el) != "ExchangeRate":
                continue
            code = text_of(el, "ISO").upper()
            try:
                amount = float(text_of(el, "Amount") or 1)
                rate = float(text_of(el, "Rate"))
            except ValueError:
                continue
            if code in self.currencies and amount > 0 and rate > 0:
                amd_per_unit[code] = rate / amount

        rates: dict[str, float] = {}
        if amd_per_unit:
            if "USD" not in amd_per_unit:
                raise RateSourceError("CBA answer has no USD rate")
            usd = amd_per_unit["USD"]
            rates = {code: usd / per_unit for code, per_unit in amd_per_unit.items()}
            rates["USD"] = 1.0
            rates[BASE_CURRENCY] = usd
        return (
            self._date(text_of(result, "CurrentDate")),
            rates,
            self._date(text_of(result, "PreviousAvailableDate")),
        )

    @staticmethod
    def _date(value: str) -> Optional[date]:
        try:
            return datetime.fromisoformat(value[:10]).date() if value else None
        except ValueError:
            return None


class CurrencyApiClient:
    """currencyapi.com, free plan: 300 requests a month, 10 a minute."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        currencies: Sequence[str] = SUPPORTED_CURRENCIES,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self.currencies = tuple(currencies)
        self.timeout = timeout

    def latest(self) -> RateSnapshot:
        key = (self._api_key or os.getenv("CURRENCY_API_KEY", "")).strip()
        if not key:
            raise RateSourceError("CURRENCY_API_KEY is not set")
        query = urllib.parse.urlencode({"apikey": key, "currencies": ",".join(self.currencies)})
        try:
            with urllib.request.urlopen(f"{API_URL}?{query}", timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # the message never contains the URL (or the key)
            raise RateSourceError(f"currencyapi answered HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RateSourceError(f"currencyapi is not reachable: {getattr(exc, 'reason', exc)}") from None
        except ValueError:
            raise RateSourceError("currencyapi sent something that is not JSON") from None
        return self.parse(payload)

    def parse(self, payload: dict[str, Any]) -> RateSnapshot:
        try:
            data = payload["data"]
            rates = {c: float(data[c]["value"]) for c in self.currencies if c in data}
            rates.setdefault("USD", 1.0)
            day = datetime.fromisoformat(
                str(payload["meta"]["last_updated_at"]).replace("Z", "+00:00")
            ).date()
        except (KeyError, TypeError, ValueError) as exc:
            raise RateSourceError(f"Unexpected currencyapi answer: {exc}") from None
        if BASE_CURRENCY not in rates or any(v <= 0 for v in rates.values()):
            raise RateSourceError("currencyapi answer has no usable AMD rate")
        return RateSnapshot(day, rates, SOURCE_API)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


class ExchangeRateService:
    """Gets the rates each transaction needs without wasting requests.

    CBA rates come first: every business day a transaction falls on is asked
    for once and saved. currencyapi is only used for currencies the CBA
    doesn't quote, or when no CBA rate could be had at all.
    """

    def __init__(
        self,
        store: Optional[RateStore] = None,
        source: Optional[RateSource] = None,
        refresh_days: Optional[float] = None,
        clock: Callable[[], datetime] = datetime.now,
        cba: Optional[DailyRateSource] = None,
        use_cba: bool = True,
    ) -> None:
        self._store = store or RateStore()
        self._source = source or CurrencyApiClient()
        self._cba: Optional[DailyRateSource] = (cba or CbaRateSource()) if use_cba else None
        self.refresh_days = (
            refresh_days if refresh_days is not None
            else _env_float("CURRENCY_REFRESH_DAYS", DEFAULT_REFRESH_DAYS)
        )
        self._clock = clock
        # CBA days that just failed, so Streamlit reruns don't ask again at once.
        self._cba_tried: dict[date, datetime] = {}

    # CBA
    def rates_for(
        self, days: Iterable[date], required: Sequence[str]
    ) -> tuple[list[RateSnapshot], bool]:
        """Every saved snapshot, after fetching the CBA days ``days`` need.

        Returns ``(snapshots, stale)``. ``stale`` is True when some rate could
        not be downloaded, so the caller can say the result may be old.
        """
        file = self._store.load()
        stale = False
        extra: list[RateSnapshot] = []  # today's rates before the CBA publishes them
        if self._cba is not None:
            stale, extra = self._fetch_cba(file, days)
        cba_has = {c for s in file.of(SOURCE_CBA) + extra for c in s.rates}
        need_api = [c for c in required if c not in cba_has]
        if need_api:
            _, api_stale = self.current(required=need_api)
            stale = stale or api_stale
            file = self._store.load()
        return file.snapshots + extra, stale

    def _fetch_cba(self, file: RateFile, days: Iterable[date]) -> tuple[bool, list[RateSnapshot]]:
        assert self._cba is not None
        now = self._clock()
        today = now.date()
        saved = {s.day for s in file.of(SOURCE_CBA)}
        wanted = sorted({self.cba_day(d, today) for d in days})
        todo = [
            d for d in wanted
            if d not in saved
            and not (d in self._cba_tried and now - self._cba_tried[d] < CBA_RETRY_AFTER)
        ][:MAX_CBA_REQUESTS]
        if not todo:
            return False, []

        failed = False
        extra: list[RateSnapshot] = []
        changed = False
        with ThreadPoolExecutor(max_workers=CBA_WORKERS) as pool:
            results = list(pool.map(self._try_cba, todo))
        for day, snap in zip(todo, results):
            if snap is None:
                self._cba_tried[day] = now
                failed = True
            elif day >= today and snap.rate_date < day:
                # Today's rates aren't published yet: use the previous ones
                # now, but don't save them, so the real ones replace them.
                extra.append(snap)
                self._cba_tried[day] = now
            else:
                file.put(snap)
                changed = True
        if changed:
            self._store.save(file)
        return failed, extra

    def _try_cba(self, day: date) -> Optional[RateSnapshot]:
        assert self._cba is not None
        try:
            return self._cba.rates_on(day)
        except RateSourceError as exc:
            logger.warning("CBA rates for %s not downloaded: %s", day, exc)
            return None

    @staticmethod
    def cba_day(when: date, today: date) -> date:
        """Business day whose CBA rates apply to ``when`` (never after today)."""
        return business_day(min(when, today))

    def today(self) -> date:
        return self._clock().date()

    # currencyapi
    def current(self, required: Sequence[str] = ()) -> tuple[list[RateSnapshot], bool]:
        """Saved snapshots after a currencyapi refresh if one is due.

        ``required``: currencies the caller needs. If the saved rates miss one
        of them (for example AED, added after the file was first written), a
        refresh is due even inside the normal 3-day wait.

        The flag is True when a refresh was due but failed, so the caller can
        say the rates may be old.
        """
        file = self._store.load()
        now = self._clock()
        if not self._due(file, now, required):
            return file.snapshots, False

        file.last_attempt = now
        try:
            latest = self._source.latest()
        except RateSourceError as exc:
            logger.warning("Exchange rates not refreshed: %s", exc)
            file.last_failed = now
            self._store.save(file)
            return file.snapshots, True

        file.last_checked = now
        file.last_failed = None
        self._add(file, latest)
        self._store.save(file)
        return file.snapshots, False

    def _due(self, file: RateFile, now: datetime, required: Sequence[str] = ()) -> bool:
        api = file.of(SOURCE_API)
        have = set(api[-1].rates) if api else set()
        missing = any(c not in have for c in (*required, BASE_CURRENCY))
        wait = RETRY_MISSING_AFTER if missing else RETRY_AFTER
        if file.last_failed is not None and now - file.last_failed < wait:
            return False
        if missing:
            return True
        return file.last_checked is None or now - file.last_checked >= timedelta(days=self.refresh_days)

    def _add(self, file: RateFile, latest: RateSnapshot) -> None:
        """Keep every new day's rates; a second answer for the same day replaces it."""
        api = file.of(SOURCE_API)
        if not api or latest.day >= api[-1].day:
            file.put(latest)
        # An answer older than the last snapshot is ignored.


# Conversion
@dataclass(frozen=True)
class ConversionInfo:
    """What happened to one statement; the UI turns it into a message.

    ``rates_used`` holds ``(source, date)`` pairs, e.g. ``("cba", 2026-12-04)``.
    """

    currency: str = BASE_CURRENCY
    rates_used: tuple[tuple[str, date], ...] = ()
    approximate_rows: int = 0
    stale: bool = False

    @property
    def converted(self) -> bool:
        return self.currency != BASE_CURRENCY

    def dates(self, source: str) -> list[date]:
        return sorted(d for s, d in self.rates_used if s == source)

    @property
    def rate_dates(self) -> tuple[date, ...]:
        return tuple(sorted({d for _, d in self.rates_used}))


class _RatePicker:
    """Chooses the snapshot for one currency and one transaction date."""

    def __init__(self, snapshots: list[RateSnapshot], today: date) -> None:
        self._snapshots = snapshots
        self._today = today
        self._cache: dict[tuple[str, str], list[RateSnapshot]] = {}

    def _list(self, source: str, code: str) -> list[RateSnapshot]:
        key = (source, code)
        if key not in self._cache:
            self._cache[key] = sorted(
                (s for s in self._snapshots if s.source == source and s.has(code)),
                key=lambda s: s.day,
            )
        return self._cache[key]

    def has(self, code: str) -> bool:
        return bool(self._list(SOURCE_CBA, code) or self._list(SOURCE_API, code))

    def pick(self, code: str, when: Any) -> tuple[RateSnapshot, bool]:
        """``(snapshot, approximate)``. CBA first, currencyapi when CBA lacks ``code``.

        A CBA rate is exact when it is the one of the transaction's business
        day. Otherwise the newest earlier one is used and marked approximate.
        """
        day = pd.Timestamp(when).date()
        cba = self._list(SOURCE_CBA, code)
        if cba:
            target = ExchangeRateService.cba_day(day, self._today)
            snap, before = self._newest(cba, target)
            return snap, before or snap.day != target
        snap, before = self._newest(self._list(SOURCE_API, code), day)
        return snap, before

    @staticmethod
    def _newest(eligible: list[RateSnapshot], day: date) -> tuple[RateSnapshot, bool]:
        """Newest snapshot on or before ``day``; the earliest one (and True) if none."""
        pos = bisect_right([s.day for s in eligible], day) - 1
        if pos < 0:
            return eligible[0], True
        return eligible[pos], False


class CurrencyConverter:
    """Converts ``amount`` to AMD and keeps ``original_amount`` / ``original_currency``."""

    def __init__(self, rates: Optional[ExchangeRateService] = None) -> None:
        self._rates = rates or ExchangeRateService()

    def convert(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ConversionInfo]:
        out = df.copy()
        if "original_amount" not in out.columns:
            out["original_amount"] = out["amount"]
        if "original_currency" not in out.columns:
            out["original_currency"] = BASE_CURRENCY

        foreign = out["original_currency"] != BASE_CURRENCY
        if not foreign.any():
            return out, ConversionInfo()

        currencies = sorted(set(out.loc[foreign, "original_currency"]))
        days = [pd.Timestamp(d).date() for d in out.loc[foreign, "date"]]
        snapshots, stale = self._rates.rates_for(days, currencies)
        picker = _RatePicker(snapshots, self._rates.today())
        for code in currencies:
            if not picker.has(code):
                raise RatesUnavailableError(code)

        used: set[tuple[str, date]] = set()
        approximate = 0
        amounts = out["amount"].astype(float).copy()
        for idx in out.index[foreign]:
            code = out.at[idx, "original_currency"]
            snap, approx = picker.pick(code, out.at[idx, "date"])
            approximate += approx
            amounts.at[idx] = round(snap.to_amd(float(out.at[idx, "original_amount"]), code), 2)
            used.add((snap.source, snap.rate_date))
        out["amount"] = amounts
        info = ConversionInfo(
            currency=currencies[0] if len(currencies) == 1 else ", ".join(currencies),
            rates_used=tuple(sorted(used)),
            approximate_rows=approximate,
            stale=stale,
        )
        return out, info

    def to_currency(self, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, ConversionInfo]:
        """Copy of ``df`` with ``amount`` shown in ``target`` instead of AMD.

        Used for the explorer table and its CSV / Excel export; stored data is
        never changed. Each row uses the rate of its own date, like the
        import does. Rows that were already in ``target`` get their original
        amount back exactly, with no rounding trip through AMD.
        """
        out = df.copy()
        if target == BASE_CURRENCY or out.empty:
            return out, ConversionInfo(target)

        has_original = {"original_amount", "original_currency"} <= set(out.columns)
        same = (
            out["original_currency"] == target if has_original
            else pd.Series(False, index=out.index)
        )
        days = [pd.Timestamp(d).date() for d in out.loc[~same, "date"]]
        snapshots, stale = self._rates.rates_for(days, (target,))
        picker = _RatePicker(snapshots, self._rates.today())
        if not picker.has(target):
            raise RatesUnavailableError(target)

        used: set[tuple[str, date]] = set()
        approximate = 0
        amounts = []
        for idx in out.index:
            if same.at[idx]:
                amounts.append(round(float(out.at[idx, "original_amount"]), 2))
                continue
            snap, approx = picker.pick(target, out.at[idx, "date"])
            approximate += approx
            used.add((snap.source, snap.rate_date))
            amounts.append(round(float(out.at[idx, "amount"]) / snap.amd_price(target), 2))
        out["amount"] = pd.Series(amounts, index=out.index, dtype=float)
        return out, ConversionInfo(target, tuple(sorted(used)), approximate, stale)


if __name__ == "__main__":  # python -m modules.currency 2026-12-06
    import sys

    asked = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    real_day = ExchangeRateService.cba_day(asked, date.today())
    snap = CbaRateSource().rates_on(real_day)
    print(f"{asked} -> CBA rates of {snap.rate_date.strftime('%d-%m-%Y')}")
    for code in SUPPORTED_CURRENCIES:
        if code != BASE_CURRENCY and snap.has(code):
            print(f"  1 {code} = {snap.amd_price(code):.4f} AMD")
