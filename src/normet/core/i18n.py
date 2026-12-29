"""Bilingual template translation engine for reports, UI, and figures."""

from __future__ import annotations

import html as _html
import re
from collections.abc import Sequence
from functools import cache
from typing import Any

LANGUAGES: dict[str, str] = {"en": "English", "zh": "中文"}
HTML_LANG = {"en": "en", "zh": "zh-CN"}
_NUM = r"[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?"
_MARK = re.compile(r"\{([ns])(\d+)\}")
_SPACE = re.compile(r"\s+")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH_ALT = "|".join(_MONTHS)
_DATE = re.compile(
    rf"(?:(\d{{4}})-)?({_MONTH_ALT})(?:-(\d{{1,2}}))?( \d{{1,2}}:\d{{2}}(?::\d{{2}}))?"
)
_DAY_FIRST = re.compile(rf"(?:(\d{{1,2}}:\d{{2}}) )?(?:(\d{{1,2}}) )?({_MONTH_ALT})(?: (\d{{4}}))?")
_WORDLIKE = r"(?:\w|\{[ns]\d+\})"
_COUNTED = re.compile(r"( )([a-z]{3,})(?![\w{])")
_SLOT_UNIT = re.compile(r"(.+?)( \([^()]*\))?")
_CJK_CHAR = re.compile(r"[㐀-鿿豈-﫿]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
TAG_SPLIT = re.compile(r"(<!--.*?-->|<[^>]*>)", re.S)
NOT_PROSE = ("script", "style", "pre", "code")
_FONTS = {
    "zh": (
        "Hiragino Sans GB",
        "PingFang SC",
        "STHeiti",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    )
}

_Pat = re.Pattern[str]
Catalogue = tuple[
    dict[str, str],
    Sequence[tuple[_Pat, str]],
    Sequence[tuple[_Pat, _Pat, str]],
    tuple[str, ...] | None,
    dict[str, str],
]


def check_language(lang: str) -> str:
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be one of {', '.join(LANGUAGES)}, not {lang!r}")
    return lang


def _either_number(word: str) -> str:
    """Singular/plural regex pattern for a counted English word."""
    if word.endswith("ies"):
        return re.escape(word[:-3]) + "(?:y|ies)"
    if word.endswith("y") and word[-2] not in "aeiou":
        return re.escape(word[:-1]) + "(?:y|ies)"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return re.escape(word[:-2]) + "(?:es)?"
    if word.endswith(("ch", "sh", "ss", "x")):
        return re.escape(word) + "(?:es)?"
    return re.escape(word[:-1] if word.endswith("s") else word) + "s?"


def _compile(template: str, whole: bool = True, sentences: bool = True) -> _Pat:
    parts, pos = [], 0
    for m in _MARK.finditer(template):
        parts.append(re.escape(template[pos : m.start()]))
        kind, name = m.group(1), m.group(1) + m.group(2)
        if sentences:
            free = r".+?" if whole else r"\S.*?"
        else:
            free = r"(?:(?!\. [A-Z(]| · | \| ).)+?" if whole else r"\S(?:(?!\. [A-Z(]| · | \| ).)*?"
        parts.append(f"(?P<{name}>{_NUM if kind == 'n' else free})")
        pos = m.end()
        word = _COUNTED.match(template, pos) if kind == "n" and not sentences else None
        if word:
            parts.append(re.escape(word.group(1)) + _either_number(word.group(2)))
            pos = word.end()
    parts.append(re.escape(template[pos:]))
    body = "".join(parts)
    if not whole:
        if re.match(_WORDLIKE, template):
            body = r"(?<!\w)" + body
        if re.search(_WORDLIKE + r"$", template):
            body += r"(?!\w)"
    return re.compile(body, re.S)


def build_catalogue(
    texts: dict[str, str],
    inner: dict[str, str] | None = None,
    date_parts: tuple[str, ...] | None = None,
    sentences: bool = True,
    slots: dict[str, str] | None = None,
) -> Catalogue:
    """Compile templates, inner phrases, date formats, and slot words into a catalogue."""
    exact, patterns = {}, []
    for en, tr in texts.items():
        en = _SPACE.sub(" ", en).strip()
        if _MARK.search(en):
            patterns.append((len(_MARK.sub("", en)), _compile(en, sentences=sentences), tr))
        else:
            exact[en] = tr
    patterns.sort(key=lambda p: -p[0])
    phrases = [
        (
            _compile(_SPACE.sub(" ", en), whole=False, sentences=sentences),
            _compile(_SPACE.sub(" ", en), sentences=sentences),
            tr,
        )
        for en, tr in (inner or {}).items()
    ]
    return exact, [(p, tr) for _, p, tr in patterns], phrases, date_parts, dict(slots or {})


def _slot_word(part: str, slots: dict[str, str]) -> str | None:
    m = _SLOT_UNIT.fullmatch(part)
    return slots[m.group(1)] + (m.group(2) or "") if m and m.group(1) in slots else None


def _phrases(text: str, cat: Catalogue) -> str:
    words = [_slot_word(p, cat[4]) for p in text.split(" × ")]
    if all(w is not None for w in words):
        return " × ".join(w for w in words if w is not None)
    for pattern, _, tr in cat[2]:

        def fill(m: re.Match[str], t: str = tr) -> str:
            return t.format(**m.groupdict())

        text = pattern.sub(fill, text)
    return text


def _fmt_date(
    year: str | None, month: str, day: str | None, time: str, date: tuple[str, ...]
) -> str:
    return (
        (date[0].format(int(year)) if year else "")
        + date[1].format(_MONTHS.index(month) + 1)
        + (date[2].format(int(day)) if day else "")
        + time
    )


def translate(text: str, lang: str, catalogue: Catalogue | None = None) -> str | None:
    """Translate ``text`` into ``lang``, returning ``None`` when unmatched."""
    if lang == "en":
        return text
    cat = catalogue if catalogue is not None else _catalogue(lang)
    exact, patterns, inner, date, _ = cat
    key = _SPACE.sub(" ", text).strip()
    if key in exact:
        return exact[key]
    for pattern, tr in patterns:
        if m := pattern.fullmatch(key):
            return tr.format(
                **{k: (_phrases(v, cat) if k[0] == "s" else v) for k, v in m.groupdict().items()}
            )
    for _, whole, tr in inner:
        if m := whole.fullmatch(key):
            return tr.format(**m.groupdict())
    if date and (m := _DATE.fullmatch(key)):
        yr, mo, dy, tm = m.groups()
        return _fmt_date(yr, mo, dy, tm or "", date)
    if date and (m := _DAY_FIRST.fullmatch(key)):
        tm, dy, mo, yr = m.groups()
        return _fmt_date(yr, mo, dy, " " + tm if tm else "", date)
    return None


_extra_texts: dict[str, str] = {}


def register_translation_bundle(lang: str, texts: dict[str, str]) -> None:
    """Extend or override Chinese translations, including reverse name lookups."""
    from string import Formatter

    from .exceptions import ConfigError

    if lang != "zh":
        raise ConfigError(f"Translation bundles require target language 'zh', got {lang!r}.")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in texts.items()):
        raise ConfigError("Translation keys and values must be strings.")
    # Compile before changing the live catalogue, so a bad pattern cannot poison it.
    try:
        for key, value in texts.items():
            slots = {match[1] + match[2] for match in _MARK.finditer(key)}
            fields = set()
            for _, field, spec, conversion in Formatter().parse(value):
                if spec or conversion:
                    raise ConfigError(f"Unsupported translation field format in {value!r}.")
                if field is not None:
                    fields.add(field)
            if fields != slots:
                raise ConfigError(f"Translation placeholders do not match {key!r}.")
        build_catalogue(texts, sentences=False)
    except (ValueError, re.error) as exc:
        raise ConfigError(f"Invalid translation template: {exc}") from exc
    _extra_texts.update(texts)
    _catalogue.cache_clear()
    _back_translation.cache_clear()


@cache
def _catalogue(lang: str) -> Catalogue:
    if check_language(lang) == "en":
        return build_catalogue({})
    from ._i18n_zh_data import _REPORT_ZH, DATE_PARTS, INNER, TEXTS

    return build_catalogue(
        {**TEXTS, **_REPORT_ZH, **_extra_texts}, INNER, DATE_PARTS, sentences=False
    )


@cache
def _back_translation(lang: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for en, tr in _catalogue(lang)[0].items():
        out.setdefault(tr, en)
    return out


def written_language(text: str) -> str | None:
    """Detect whether ``text`` is primarily ``'zh'``, ``'en'``, or neither (``None``)."""
    cjk, words = len(_CJK_CHAR.findall(text or "")), len(_LATIN_WORD.findall(text or ""))
    return "zh" if cjk > words else ("en" if words else None)


def localize_names(names: list[str], lang: str) -> list[str]:
    """Translate known catalogue names into ``lang`` (or back to English)."""
    check_language(lang)
    if lang == "en":
        back: dict[str, str] = {}
        for code in LANGUAGES:
            if code != "en":
                back.update(_back_translation(code))
        return [back.get(n, n) for n in names]
    exact = _catalogue(lang)[0]
    return [exact.get(n, n) for n in names]


def tag_name(piece: str) -> str:
    """Extract lowercase element name from an HTML tag piece."""
    m = re.match(r"</?\s*([A-Za-z][\w-]*)", piece)
    return m.group(1).lower() if m else ""


def html_texts(page: str) -> list[str]:
    """Extract readable prose segments from an HTML document."""
    out, skip = [], 0
    for piece in TAG_SPLIT.split(page):
        if piece.startswith("<"):
            if tag_name(piece) in NOT_PROSE:
                skip += -1 if piece.startswith("</") else 1
            continue
        text = _SPACE.sub(" ", _html.unescape(piece)).strip()
        if skip <= 0 and re.search(r"[A-Za-z]{2}", text):
            out.append(text)
    return out


def localize_html(page: str, lang: str, catalogue: Catalogue | None = None) -> str:
    """Translate prose nodes and ``<html lang>`` in an HTML page."""
    if lang == "en":
        return page
    pieces, skip = TAG_SPLIT.split(page), 0
    for i, piece in enumerate(pieces):
        if piece.startswith("<"):
            tag = tag_name(piece)
            if tag in NOT_PROSE:
                skip += -1 if piece.startswith("</") else 1
            elif tag == "html" and not piece.startswith("</"):
                code = HTML_LANG[lang]
                pieces[i] = (
                    re.sub(r"""\blang=(["'])[^"']*\1""", f'lang="{code}"', piece)
                    if re.search(r"\blang=", piece)
                    else f'{piece[:5]} lang="{code}"{piece[5:]}'
                )
        elif (
            skip <= 0
            and piece.strip()
            and (tr := translate(_html.unescape(piece), lang, catalogue)) is not None
        ):
            lead = piece[: len(piece) - len(piece.lstrip())]
            trail = piece[len(piece.rstrip()) :]
            pieces[i] = lead + _html.escape(tr, quote=False) + trail
    return "".join(pieces)


@cache
def figure_font(lang: str) -> str | None:
    """Find the first installed fallback font covering ``lang``, or ``None``."""
    if lang not in _FONTS:
        return None
    from matplotlib import font_manager as fm

    for name in _FONTS[lang]:
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return None


def _words(s: str, lang: str) -> str:
    if "$" in s or not re.search(r"[A-Za-z]{2}", s):
        return s
    if "\n" in s:
        return "\n".join(_words(line, lang) for line in s.split("\n"))
    return translate(s, lang) or s


@cache
def translating_formatter() -> type:
    """Return a matplotlib ``Formatter`` wrapper that localizes word tick labels."""
    from matplotlib.ticker import Formatter

    class Translating(Formatter):
        def __init__(self, inner: Any, lang: str) -> None:
            self.inner, self.lang = inner, lang

        def __call__(self, x: float, pos: int | None = None) -> str:
            return _words(self.inner(x, pos), self.lang)

        def format_ticks(self, values: Any) -> list[str]:
            return [_words(s, self.lang) for s in self.inner.format_ticks(values)]

        def get_offset(self) -> str:
            return _words(self.inner.get_offset(), self.lang)

        def set_axis(self, axis: Any) -> None:
            super().set_axis(axis)
            self.inner.set_axis(axis)

        def set_locs(self, locs: Any) -> None:
            self.inner.set_locs(locs)

        def format_data_short(self, value: Any) -> str:
            return self.inner.format_data_short(value)

    return Translating


def localize_figure(fig: Any, lang: str) -> None:
    """Localize text artists and word tick formatters on a matplotlib figure."""
    if lang == "en" or (font := figure_font(lang)) is None:
        return
    from matplotlib.text import Text

    translating = translating_formatter()

    def fallback(t: Any) -> None:
        families = list(t.get_fontfamily())
        if font not in families:
            t.set_fontfamily(families + [font])

    for t in fig.findobj(Text):
        s = t.get_text()
        if not s or not s.strip() or "$" in s:
            continue
        tr = translate(s, lang)
        if tr is not None and tr != s:
            t.set_text(tr)
            fallback(t)
        elif _CJK_CHAR.search(s):
            fallback(t)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for get, put in (
                (axis.get_major_formatter, axis.set_major_formatter),
                (axis.get_minor_formatter, axis.set_minor_formatter),
            ):
                if not isinstance(get(), translating):
                    put(translating(get(), lang))
            labels = axis.get_ticklabels(which="both")
            families = list(labels[0].get_fontfamily()) if labels else ["sans-serif"]
            if font not in families:
                axis.set_tick_params(which="both", labelfontfamily=families + [font])
            fallback(axis.offsetText)
