"""The Assistant's conversation view: bubbles, Markdown/TeX, tool rows, cards, find, and zoom."""

from __future__ import annotations

import html
import re
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from ._widgets import cfg, hbox, vbox

ZOOM_KEY, ZWSP, _BREAK_AT, _BREAK_MIN = "assistant/zoom", "\u200b", 24, 28
_TEX = {
    r"\to": "→",
    r"\rightarrow": "→",
    r"\leftarrow": "←",
    r"\Rightarrow": "⇒",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\leq": "≤",
    r"\le": "≤",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\sim": "~",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\infty": "∞",
    r"\Delta": "Δ",
    r"\delta": "δ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\sigma": "σ",
    r"\mu": "μ",
    r"\chi": "χ",
    r"\lambda": "λ",
    r"\rho": "ρ",
    r"\theta": "θ",
    r"\epsilon": "ε",
    r"\sum": "Σ",
    r"\%": "%",
    r"\,": " ",
    r"\;": " ",
    r"\quad": " ",
    r"\left": "",
    r"\right": "",
    r"\ldots": "…",
    r"\dots": "…",
}
_MATH_SRC = r"\$\$(.+?)\$\$|(?<![\w$])\$(?=\S)([^$\n]*?\S)\$(?![\w$])"
_MATH, _MATH_OR_CODE = (
    re.compile(_MATH_SRC, re.S),
    re.compile(r"(```.*?```|`[^`\n]*`)|" + _MATH_SRC, re.S),
)


def _mix(a: Qg.QColor, b: Qg.QColor, t: float) -> Qg.QColor:
    return Qg.QColor.fromRgbF(
        a.redF() + (b.redF() - a.redF()) * t,
        a.greenF() + (b.greenF() - a.greenF()) * t,
        a.blueF() + (b.blueF() - a.blueF()) * t,
    )


def contrast(a: Qg.QColor, b: Qg.QColor) -> float:
    def lum(c: Qg.QColor) -> float:
        ch = [
            v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
            for v in (c.redF(), c.greenF(), c.blueF())
        ]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class Look:
    """Conversation colours and font sizes derived from the application palette."""

    def __init__(self, zoom: float = 0.0, palette: Qg.QPalette | None = None) -> None:
        pal, role = palette or Qw.QApplication.palette(), Qg.QPalette.ColorRole
        g, ink = pal.color(role.Base), pal.color(role.Text)
        self.dark = dark = g.lightnessF() < 0.5
        self.ground, self.text, self.muted, self.faint = (
            g,
            _mix(ink, g, 0.08),
            _mix(ink, g, 0.42),
            _mix(ink, g, 0.62),
        )
        self.bubble, self.card = (
            _mix(g, ink, 0.12 if dark else 0.055),
            _mix(g, ink, 0.035 if dark else 0.0),
        )
        self.border, self.code, self.hover = (
            _mix(g, ink, 0.20 if dark else 0.13),
            _mix(g, ink, 0.09 if dark else 0.045),
            _mix(g, ink, 0.06 if dark else 0.035),
        )
        self.accent, self.on_accent = (
            Qg.QColor("#e5e5ea" if dark else "#2c2c2e"),
            Qg.QColor("#1c1c1e" if dark else "#ffffff"),
        )
        self.ok, self.warn, self.err = (
            Qg.QColor("#32d74b" if dark else "#248a3d"),
            Qg.QColor("#ff9f0a" if dark else "#b25e00"),
            Qg.QColor("#ff6961" if dark else "#c42b1c"),
        )
        self.ok_ground, self.warn_ground, self.err_ground = (
            _mix(g, self.ok, 0.12 if dark else 0.08),
            _mix(g, self.warn, 0.14 if dark else 0.08),
            _mix(g, self.err, 0.13 if dark else 0.07),
        )
        base = Qw.QApplication.font().pointSizeF()
        self.size = max(9.0, (base if base > 0 else 13.0) + zoom)
        self.small, self.code_size = max(8.0, self.size - 1.5), max(8.0, self.size - 2.0)
        self.mono = Qg.QFontDatabase.systemFont(Qg.QFontDatabase.SystemFont.FixedFont).family()
        self.key = (g.rgb(), ink.rgb(), self.accent.rgb(), self.size)

    def font(
        self, size: float | None = None, *, mono: bool = False, bold: bool = False
    ) -> Qg.QFont:
        f = (
            Qg.QFontDatabase.systemFont(Qg.QFontDatabase.SystemFont.FixedFont)
            if mono
            else Qg.QFont(Qw.QApplication.font())
        )
        f.setPointSizeF(size or self.size)
        if bold:
            f.setBold(True)
        return f


def sheet(k: Look) -> str:
    c = Qg.QColor.name
    return (
        f"QScrollArea#chatview {{ background: {c(k.ground)}; border: 1px solid {c(k.border)}; border-radius: 10px; }}"
        "QScrollArea#chatview > QWidget#qt_scrollarea_viewport, QWidget#chat, QScrollArea#wide, QScrollArea#wide > QWidget > QWidget { background: transparent; border: none; }"
        f"QWidget#chat QLabel {{ color: {c(k.text)}; background: transparent; }}"
        f'QWidget#chat QLabel[tone="muted"] {{ color: {c(k.muted)}; }} QWidget#chat QLabel[tone="faint"] {{ color: {c(k.faint)}; }}'
        f'QWidget#chat QLabel[tone="ok"] {{ color: {c(k.ok)}; }} QWidget#chat QLabel[tone="warn"] {{ color: {c(k.warn)}; }} QWidget#chat QLabel[tone="error"] {{ color: {c(k.err)}; }}'
        f'QFrame#claim_audit[status="verified"] {{ background: {c(k.ok_ground)}; border: 1px solid {c(k.ok)}; border-radius: 10px; padding: 2px 9px; }}'
        f'QFrame#claim_audit[status="warning"] {{ background: {c(k.warn_ground)}; border: 1px solid {c(k.warn)}; border-radius: 10px; padding: 2px 9px; }}'
        f"QFrame#you {{ background: {c(k.bubble)}; border-radius: 12px; }} QFrame#proposal {{ background: {c(k.card)}; border: 1px solid {c(k.border)}; border-radius: 10px; }}"
        f"QFrame#trouble {{ background: {c(k.err_ground)}; border-radius: 8px; }}"
        f'QFrame#tool {{ border-radius: 7px; }} QFrame#tool[open="true"], QFrame#tool[clickable="true"]:hover {{ background: {c(k.hover)}; }}'
        f"QPushButton#apply {{ background: {c(k.accent)}; color: {c(k.on_accent)}; border: none; border-radius: 7px; padding: 5px 14px; font-weight: 600; }}"
        f"QPushButton#apply:hover {{ background: {c(k.accent.lighter(112) if not k.dark else k.accent.darker(108))}; }}"
        f"QPushButton#apply:disabled {{ background: {c(k.border)}; color: {c(k.muted)}; }}"
        f"QToolButton#to_end {{ background: {c(k.card if k.dark else k.ground)}; color: {c(k.text)}; border: 1px solid {c(k.border)}; border-radius: 14px; }}"
        f"QToolButton#to_end:hover {{ background: {c(k.hover)}; }}"
        f"QFrame#find {{ background: {c(k.ground)}; border: 1px solid {c(k.border)}; border-radius: 8px; }}"
        f"QFrame#find QLineEdit {{ background: transparent; border: none; color: {c(k.text)}; }} QFrame#find QLabel {{ color: {c(k.muted)}; background: transparent; }}"
        f"QFrame#find QToolButton {{ background: transparent; border: none; color: {c(k.text)}; padding: 0px 4px; }} QFrame#find QToolButton:hover {{ background: {c(k.hover)}; border-radius: 4px; }}"
    )


def composer_sheet(k: Look) -> str:
    c = Qg.QColor.name
    return (
        f"QFrame#composer {{ background: {c(k.ground)}; border: 1px solid {c(k.border)}; border-radius: 12px; }}"
        f'QFrame#composer[focus="true"] {{ border: 1px solid {c(k.accent)}; }}'
        f"QPlainTextEdit#composer_input {{ background: transparent; border: none; color: {c(k.text)}; }}"
        f"QPushButton#composer_send {{ background: {c(k.accent)}; color: {c(k.on_accent)}; border: none; border-radius: 7px; padding: 4px 14px; font-weight: 600; }}"
        f"QPushButton#composer_send:hover {{ background: {c(k.accent.lighter(112) if not k.dark else k.accent.darker(108))}; }} QPushButton#composer_send:disabled {{ background: {c(k.border)}; color: {c(k.muted)}; }}"
        f"QPushButton#composer_stop, QPushButton#composer_new {{ background: transparent; color: {c(k.text)}; border: 1px solid {c(k.border)}; border-radius: 7px; padding: 4px 10px; }}"
        f"QToolButton#composer_slash {{ background: transparent; color: {c(k.text)}; border: 1px solid {c(k.border)}; border-radius: 7px; padding: 4px 18px 4px 10px; }}"
        f"QToolButton#composer_slash::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: right center; right: 5px; }}"
        f"QPushButton#composer_new:hover, QToolButton#composer_slash:hover {{ background: {c(k.hover)}; }} QPushButton#composer_stop:disabled, QPushButton#composer_new:disabled {{ color: {c(k.faint)}; }}"
    )


def _math(src: str) -> str:
    s = re.sub(
        r"\\frac\{([^{}]*)\}\{([^{}]*)\}",
        r"\1/\2",
        re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}", r"\1", src.strip()),
    )
    for cmd in sorted(_TEX, key=len, reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", lambda _m, c=cmd: _TEX[c], s)
    s = html.escape(s, quote=False)
    for pat, rep in (
        (r"_\{([^{}]*)\}", r"<sub>\1</sub>"),
        (r"\^\{([^{}]*)\}", r"<sup>\1</sup>"),
        (r"_(\w)", r"<sub>\1</sub>"),
        (r"\^(\w)", r"<sup>\1</sup>"),
    ):
        s = re.sub(pat, rep, s)
    return s.replace("{", "").replace("}", "")


def _md(md: str) -> str:
    maths: list[str] = []

    def keep(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            return m.group(0)
        maths.append(m.group(2) if m.group(2) is not None else m.group(3))
        return f"NORMETMATH{len(maths) - 1}X"

    doc = Qg.QTextDocument()
    doc.setMarkdown(
        _MATH_OR_CODE.sub(keep, md), Qg.QTextDocument.MarkdownFeature.MarkdownDialectGitHub
    )
    text = doc.toHtml()
    text = text[text.find("<body") :] if "<body" in text else text
    return re.sub(r"NORMETMATH(\d+)X", lambda m: _math(maths[int(m.group(1))]), text)


def markdown_html(md: str, k: Look) -> str:
    """Render Markdown + inline TeX as Qt HTML styled for *k*."""
    text = re.sub(
        r"font-size:(xx-large|x-large|large|medium|small|x-small);",
        f"font-size:{k.size:.1f}pt;",
        _md(md),
    )
    text = re.sub(r"</h[1-6]>", "</p>", re.sub(r"<h[1-6](\s[^>]*)?>", r"<p\1>", text)).replace(
        "margin-top:12px; margin-bottom:12px;", "margin-top:3px; margin-bottom:6px;"
    )
    text = re.sub(r'<(p|li) style="', r'<\1 style=" line-height:130%;', text)
    code = k.code.name()

    def table(m: re.Match[str]) -> str:
        t = re.sub(
            r'<table border="1" style="([^"]*)" cellpadding="\d+"',
            lambda s: (
                f'<table border="1" style="{s.group(1)} border-color:{k.border.name()}; border-style:solid;" cellpadding="5"'
            ),
            m.group(0),
            count=1,
        )
        return (
            t[: first.start()]
            + first.group(0).replace("<td", f'<td bgcolor="{code}"')
            + t[first.end() :]
            if (first := re.search(r"<tr>.*?</tr>", t, re.S))
            else t
        )

    def block(m: re.Match[str]) -> str:
        lines = re.sub(
            r'<pre style="[^"]*"',
            '<pre style=" margin-top:0px; margin-bottom:0px; white-space:pre-wrap;"',
            m.group(0).strip(),
        )
        return f'<table width="100%" cellspacing="0" cellpadding="7" bgcolor="{code}" style=" margin-top:4px; margin-bottom:6px;"><tr><td>{lines}</td></tr></table>'

    text = re.sub(
        r"(?:<pre[^>]*>.*?</pre>\s*)+",
        block,
        re.sub(r'<table border="1".*?</table>', table, text, flags=re.S),
        flags=re.S,
    )
    return text.replace(
        f"font-family:'{k.mono}';",
        f"font-family:'{k.mono}'; font-size:{k.code_size:.1f}pt; background-color:{code};",
    )


def _runs(text: str) -> str:
    return re.sub(
        rf"\S{{{_BREAK_MIN},}}",
        lambda m: ZWSP.join(
            m.group(0)[i : i + _BREAK_AT] for i in range(0, len(m.group(0)), _BREAK_AT)
        ),
        text,
    )


def _soften(text: str, rich: bool) -> str:
    if not rich:
        return _runs(text)
    return "".join(
        part
        if part.startswith("<")
        else "".join(
            p if p.startswith("&") else _runs(p) for p in re.split(r"(&[#a-zA-Z0-9]+;)", part)
        )
        for part in re.split(r"(<[^>]+>)", text)
    )


def _tone(w: Qw.QWidget, tone: str, prop: str = "tone") -> None:
    w.setProperty(prop, tone)
    w.style().unpolish(w)
    w.style().polish(w)


def _label(
    text: str,
    k: Look,
    *,
    rich: bool,
    keep: bool,
    tone: str | None = None,
    view: ChatView | None = None,
) -> Qw.QLabel:
    p = Qw.QSizePolicy(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Preferred)
    p.setHeightForWidth(True)
    lbl = cfg(
        Qw.QLabel(),
        props={"normetKeepText": keep, **({"tone": tone} if tone else {})},
        textFormat=Qc.Qt.TextFormat.RichText if rich else Qc.Qt.TextFormat.PlainText,
        wordWrap=True,
        sizePolicy=p,
        textInteractionFlags=Qc.Qt.TextInteractionFlag.TextSelectableByMouse
        | Qc.Qt.TextInteractionFlag.LinksAccessibleByMouse,
        openExternalLinks=True,
        font=k.font(),
        text=_soften(text, rich),
    )
    if view is not None:
        view._hook(lbl)
    return lbl


def _fill(lay: Any, widgets: list[Qw.QWidget]) -> None:
    while lay.count():
        if (w := lay.takeAt(0).widget()) is not None:
            w.hide()
            w.deleteLater()
    for w in widgets:
        lay.addWidget(w)


class _Wide(Qw.QScrollArea):
    def __init__(self, html_text: str, k: Look, view: ChatView | None = None) -> None:
        super().__init__()
        self.label = cfg(
            _label(html_text, k, rich=True, keep=True, view=view),
            wordWrap=False,
            sizePolicy=(Qw.QSizePolicy.Policy.Fixed, Qw.QSizePolicy.Policy.Fixed),
        )
        self.label.adjustSize()
        cfg(
            self,
            objectName="wide",
            frameShape=Qw.QFrame.Shape.NoFrame,
            verticalScrollBarPolicy=Qc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            horizontalScrollBarPolicy=Qc.Qt.ScrollBarPolicy.ScrollBarAsNeeded,
            widget=self.label,
            sizePolicy=(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Fixed),
        )
        self._fit()

    def set_html(self, html_text: str, k: Look) -> None:
        cfg(self.label, font=k.font(), text=_soften(html_text, True))
        self.label.adjustSize()
        self._fit()

    def _fit(self) -> None:
        self.setFixedHeight(
            self.label.height()
            + (
                self.horizontalScrollBar().sizeHint().height()
                if self.label.width() > max(1, self.width())
                else 0
            )
        )

    def resizeEvent(self, e: Any) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit()


def _parts(md: str, k: Look) -> list[tuple[bool, str]]:
    return [
        (p.startswith('<table border="1"'), p)
        for p in re.split(r'(<table border="1".*?</table>)', markdown_html(md, k), flags=re.S)
        if p.strip()
    ]


def _blocks(md: str, k: Look, view: ChatView | None = None) -> list[Qw.QWidget]:
    return [
        _Wide(p, k, view) if wide else _label(p, k, rich=True, keep=True, view=view)
        for wide, p in _parts(md, k)
    ]


class _Reply(Qw.QWidget):
    def __init__(self, md: str, k: Look, view: ChatView | None = None) -> None:
        super().__init__()
        self.md, self.view, self._kinds, self._widgets = md, view, [], []
        self.col = vbox(parent=self, margins=(2, 0, 2, 0), spacing=4)
        self.restyle(k)

    @property
    def label(self) -> Qw.QLabel | None:
        return (
            (w.label if isinstance(w := self._widgets[0], _Wide) else w) if self._widgets else None
        )  # type: ignore[return-value]

    def _set(self, k: Look) -> None:
        parts = _parts(self.md, k)
        kinds = [w for w, _ in parts]
        if kinds == self._kinds:
            for w, (_, part) in zip(self._widgets, parts, strict=True):
                w.set_html(part, k) if isinstance(w, _Wide) else cfg(
                    w, font=k.font(), text=_soften(part, True)
                )
            return
        self._kinds, self._widgets = (
            kinds,
            [
                _Wide(p, k, self.view) if w else _label(p, k, rich=True, keep=True, view=self.view)
                for w, p in parts
            ],
        )
        _fill(self.col, self._widgets)

    def set_md(self, md: str, k: Look) -> None:
        self.md = md
        self._set(k)

    def restyle(self, k: Look) -> None:
        self._set(k)

    def bare(self) -> str:
        return self.md

    def plain(self) -> str:
        return "Assistant: " + self.md


class _You(Qw.QFrame):
    def __init__(self, text: str, k: Look, room: int) -> None:
        super().__init__()
        self.text, self.label = text, _label(text, k, rich=False, keep=True)
        cfg(self, objectName="you")
        vbox(self.label, parent=self, margins=(12, 7, 12, 7))
        self.fit(k, room)

    def fit(self, k: Look, room: int) -> None:
        self.label.setFont(k.font())
        widest = max(
            self.label.fontMetrics().horizontalAdvance(ln) for ln in self.text.splitlines() or [""]
        )
        self.setFixedWidth(min(max(200, int(room * 0.85)), widest + 24))

    def bare(self) -> str:
        return self.text

    def plain(self) -> str:
        return "› " + self.text.replace("\n", "\n  ")


class _CallLine(Qw.QWidget):
    def __init__(self, call: str, k: Look) -> None:
        super().__init__()
        cut = call.find("(")
        self.name, self.rest = (call, "") if cut < 0 else (call[:cut], call[cut:])
        self.setSizePolicy(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Fixed)
        self.restyle(k)

    def restyle(self, k: Look) -> None:
        self.k, self.f = k, k.font(k.code_size, mono=True)
        self.setFixedHeight(Qg.QFontMetrics(self.f).height() + 2)
        self.update()

    def paintEvent(self, e: Any) -> None:  # noqa: N802
        p = Qg.QPainter(self)
        p.setFont(self.f)
        fm = p.fontMetrics()
        y = (self.height() + fm.ascent() - fm.descent()) // 2
        name = fm.elidedText(self.name, Qc.Qt.TextElideMode.ElideRight, self.width())
        p.setPen(self.k.text)
        p.drawText(0, y, name)
        if self.rest and (x := fm.horizontalAdvance(name)) < self.width():
            p.setPen(self.k.muted)
            p.drawText(
                x, y, fm.elidedText(self.rest, Qc.Qt.TextElideMode.ElideRight, self.width() - x)
            )
        p.end()


class _Tool(Qw.QFrame):
    def __init__(self, call: str, k: Look, view: ChatView | None = None) -> None:
        super().__init__()
        self.call, self.k, self.result, self.error, self.opened = call, k, "", False, False
        self.dot, self.line, self.chevron = (
            cfg(Qw.QLabel("●"), property=("tone", "faint")),
            _CallLine(call, k),
            cfg(Qw.QLabel(""), property=("tone", "faint")),
        )
        self.detail = cfg(
            _label("", k, rich=False, keep=True, tone="muted", view=view),
            contentsMargins=(17, 0, 0, 2),
            visible=False,
        )
        cfg(self, objectName="tool", toolTip=call)
        vbox(
            hbox(self.dot, (self.line, 1), self.chevron, margins=(0, 0, 0, 0), spacing=7),
            self.detail,
            parent=self,
            margins=(6, 2, 6, 2),
            spacing=2,
        )
        self.restyle(k)

    def restyle(self, k: Look) -> None:
        self.k = k
        self.dot.setFont(k.font(k.small - 1))
        self.line.restyle(k)
        self.chevron.setFont(k.font(k.small))
        self.detail.setFont(k.font(k.small) if self.error else k.font(k.code_size, mono=True))

    def finish(self, text: str, error: bool) -> None:
        self.result, self.error = text, error
        _tone(self.dot, "error" if error else "ok")
        if error:
            _tone(self.detail, "error")
            cfg(self.detail, font=self.k.font(self.k.small), text=_runs(text[:1200]), visible=True)
        elif text.strip():
            self.chevron.setText("›")
            self.setCursor(Qc.Qt.CursorShape.PointingHandCursor)
            _tone(self, "true", "clickable")

    def mousePressEvent(self, e: Any) -> None:  # noqa: N802
        self.toggle() if (
            not self.error and self.result.strip() and e.button() == Qc.Qt.MouseButton.LeftButton
        ) else super().mousePressEvent(e)

    def keyPressEvent(self, e: Any) -> None:  # noqa: N802
        self.toggle() if (
            not self.error
            and self.result.strip()
            and e.key() in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter, Qc.Qt.Key.Key_Space)
        ) else super().keyPressEvent(e)

    def plain(self) -> str:
        return "● " + self.call + ("\n  ⎿ " + self.result.strip()[:1200] if self.error else "")

    def toggle(self) -> None:
        self.opened = not self.opened
        cfg(
            self.detail,
            text=_runs(self.result[:4000]) + ("…" if len(self.result) > 4000 else ""),
            visible=self.opened,
        )
        self.chevron.setText("⌄" if self.opened else "›")
        _tone(self, "true" if self.opened else "false", "open")


class _Card(Qw.QFrame):
    TAGS = {"setup": "Set-up", "script": "Steps in the window", "run": "Run in the window"}

    def __init__(
        self,
        title: str,
        body: str,
        apply: Callable[[], str],
        applied: str,
        action: str,
        k: Look,
        view: ChatView | None = None,
        kind: str = "",
    ) -> None:
        super().__init__()
        self.title, self.kind, self.done = title, kind, False
        self.tag = cfg(
            _label(self.TAGS.get(kind, "Proposal"), k, rich=False, keep=False, tone="muted"),
            visible=bool(kind),
        )
        self.head, self.body = (
            _label(html.escape(title), k, rich=True, keep=False, view=view),
            _Reply(body, k, view),
        )

        def clicked() -> None:
            try:
                said = apply()
            except Exception as exc:  # noqa: BLE001
                said = f"Could not apply: {exc}"
            self.mark_done(said)

        self.button = btn = cfg(
            Qw.QPushButton(action),
            objectName="apply",
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            on={"clicked": clicked},
        )
        if applied:
            self.mark_done(applied)
        cfg(self, objectName="proposal")
        vbox(
            self.tag,
            self.head,
            self.body,
            (btn, 0, Qc.Qt.AlignmentFlag.AlignLeft),
            parent=self,
            margins=(12, 10, 12, 10),
        )
        self.restyle(k)

    def mark_done(self, text: str = "Applied") -> None:
        self.done = True
        cfg(self.button, text=text, enabled=False)

    def restyle(self, k: Look) -> None:
        self.tag.setFont(k.font(k.small))
        self.head.setFont(k.font(bold=True))
        self.button.setFont(k.font(k.small))
        self.body.restyle(k)

    def bare(self) -> str:
        return self.body.md

    def plain(self) -> str:
        return f"[{self.title}]\n{self.body.md}\n[{self.button.text()}]"


class _Note(Qw.QFrame):
    def __init__(
        self,
        text: str,
        k: Look,
        view: ChatView | None = None,
        *,
        error: bool = False,
        rich: bool = False,
    ) -> None:
        super().__init__()
        self.text, self.rich = text, rich
        self.label = _label(
            text, k, rich=rich, keep=False, tone="error" if error else "muted", view=view
        )
        if error:
            self.setObjectName("trouble")
        vbox(self.label, parent=self, margins=(10, 6, 10, 6) if error else (2, 0, 2, 0))
        self.restyle(k)

    def restyle(self, k: Look) -> None:
        self.label.setFont(k.font(k.small))

    def plain(self) -> str:
        return _label_text(self.label).replace(ZWSP, "") if self.rich else self.text


class Working(Qw.QWidget):
    FRAMES = "·✢✳✶✻✽✻✶✳✢"

    def __init__(self, k: Look) -> None:
        super().__init__()
        self.spin = Qw.QLabel(self.FRAMES[0])
        self.label = cfg(
            Qw.QLabel(""),
            sizePolicy=(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Preferred),
        )
        hbox(self.spin, (self.label, 1), parent=self, margins=(6, 2, 6, 2), spacing=8)
        self.what, self.t0, self.i = "", 0.0, 0
        self.timer = cfg(Qc.QTimer(self), on={"timeout": self._tick})
        self.restyle(k)
        self.hide()

    def restyle(self, k: Look) -> None:
        cfg(self.spin, font=k.font(k.size + 1), styleSheet=f"color: {k.accent.name()};")
        self.spin.setFixedWidth(Qg.QFontMetrics(self.spin.font()).height())
        cfg(self.label, font=k.font(k.small), styleSheet=f"color: {k.muted.name()};")

    def say(self, what: str) -> None:
        if not self.timer.isActive():
            self.t0, self.i = time.monotonic(), 0
            self.timer.start(90)
        self.what = what
        self._tick(advance=False)
        self.show()

    def stop(self) -> None:
        self.timer.stop()
        self.hide()

    def _tick(self, advance: bool = True) -> None:
        self.i += advance
        self.spin.setText(self.FRAMES[self.i % len(self.FRAMES)])
        s = int(time.monotonic() - self.t0)
        self.label.setText(self.what + (f"  ·  {s} s" if s else ""))


def _label_text(label: Qw.QLabel) -> str:
    return (
        Qg.QTextDocumentFragment.fromHtml(label.text()).toPlainText()
        if label.textFormat() == Qc.Qt.TextFormat.RichText
        else label.text()
    )


def _put_away(w: Qw.QWidget | None, host: Qw.QWidget) -> bool:
    while w is not None and w is not host:
        if w.testAttribute(Qc.Qt.WidgetAttribute.WA_WState_ExplicitShowHide) and w.isHidden():
            return True
        w = w.parentWidget()
    return False


class _FindBar(Qw.QFrame):
    def __init__(self, view: ChatView) -> None:
        super().__init__(view)
        self.view = view
        self.edit = cfg(
            Qw.QLineEdit(),
            placeholderText="Find in the conversation",
            on={"textChanged": lambda _t: view.find_again(first=True)},
        )
        self.edit.installEventFilter(self)
        self.count = Qw.QLabel("")
        btns = [
            cfg(Qw.QToolButton(), text=t, toolTip=tip, on={"clicked": fn})
            for t, tip, fn in (
                ("↑", "Previous (Shift+Enter)", lambda: view.find_step(-1)),
                ("↓", "Next (Enter)", lambda: view.find_step(1)),
                ("×", "Close (Esc)", view.close_find),
            )
        ]
        cfg(self, objectName="find", visible=False)
        hbox((self.edit, 1), self.count, *btns, parent=self, margins=(8, 2, 4, 2), spacing=2)

    def eventFilter(self, obj: Any, e: Qc.QEvent) -> bool:  # noqa: N802
        if obj is self.edit and e.type() == Qc.QEvent.Type.KeyPress:
            if (key := e.key()) == Qc.Qt.Key.Key_Escape:  # type: ignore[attr-defined]
                self.view.close_find()
                return True
            if key in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter):
                self.view.find_step(
                    -1 if (e.modifiers() & Qc.Qt.KeyboardModifier.ShiftModifier) else 1
                )  # type: ignore[attr-defined]
                return True
        return super().eventFilter(obj, e)


class ChatView(Qw.QScrollArea):
    """Scrollable conversation widget with Markdown, tools, cards, claim audit, find, and zoom."""

    restyled = Qc.Signal(object)

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        host = cfg(Qw.QWidget(), objectName="chat")
        self._lay = vbox(None, parent=host, margins=(10, 10, 10, 10), spacing=10)
        cfg(
            self,
            objectName="chatview",
            widgetResizable=True,
            frameShape=Qw.QFrame.Shape.NoFrame,
            horizontalScrollBarPolicy=Qc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            widget=host,
        )
        self._reply: _Reply | None = None
        try:
            self.zoom = float(Qc.QSettings("apai-sys", "normet-gui").value(ZOOM_KEY, 0.0))
        except (TypeError, ValueError):
            self.zoom = 0.0
        self.look = Look(self.zoom)
        self.setStyleSheet(sheet(self.look))
        self.working, self._follow = Working(self.look), True
        cfg(
            self.verticalScrollBar(),
            on={"rangeChanged": self._on_range, "valueChanged": self._on_value},
        )
        self.to_end = cfg(
            Qw.QToolButton(self),
            objectName="to_end",
            text="↓",
            toolTip="Back to the end of the conversation",
            fixedSize=(28, 28),
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            visible=False,
            on={"clicked": self.to_bottom},
        )
        self.find_bar, self._hits, self._hit, self._shown = _FindBar(self), [], -1, None
        for keys, fn in (
            (Qg.QKeySequence.StandardKey.Find, self.open_find),
            (Qg.QKeySequence.StandardKey.ZoomIn, lambda: self.zoom_by(1)),
            ("Ctrl+=", lambda: self.zoom_by(1)),
            (Qg.QKeySequence.StandardKey.ZoomOut, lambda: self.zoom_by(-1)),
            ("Ctrl+0", lambda: self.zoom_by(0)),
        ):
            cfg(
                Qg.QShortcut(Qg.QKeySequence(keys), self),
                context=Qc.Qt.ShortcutContext.WidgetWithChildrenShortcut,
                on={"activated": fn},
            )

    def _add(self, w: Qw.QWidget, align: Qc.Qt.AlignmentFlag | None = None) -> None:
        pos = self._lay.count() - 1
        self._lay.insertWidget(pos, w) if align is None else self._lay.insertWidget(
            pos, w, 0, align
        )
        for lbl in [w] if isinstance(w, Qw.QLabel) else w.findChildren(Qw.QLabel):
            self._hook(lbl)

    def _hook(self, lbl: Qw.QLabel) -> None:
        if not lbl.property("hooked"):
            cfg(
                lbl,
                property=("hooked", True),
                contextMenuPolicy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
                on={
                    "customContextMenuRequested": lambda pos, lbl=lbl: self.menu_for(lbl).exec(
                        lbl.mapToGlobal(pos)
                    )
                },
            )

    def items(self) -> list[Qw.QWidget]:
        return [
            w for i in range(self._lay.count()) if (w := self._lay.itemAt(i).widget()) is not None
        ]

    def clear(self) -> None:
        self._deselect()
        self._hits, self._hit = [], -1
        while self._lay.count() > 1:
            if (w := self._lay.takeAt(0).widget()) is not None:
                w.hide()
                w.deleteLater()
        self._reply, self._follow = None, True
        self.working.stop()

    def welcome(self, widget: Qw.QWidget) -> None:
        self._lay.insertWidget(0, widget)

    def you(self, text: str) -> None:
        self._follow = True
        self._add(_You(text, self.look, self.viewport().width()), Qc.Qt.AlignmentFlag.AlignRight)
        self._reply = None

    @property
    def writing(self) -> bool:
        return self._reply is not None

    def reply_live(self, md: str) -> None:
        self.reply(md) if self._reply is None else self._reply.set_md(md, self.look)

    def reply(self, text: str, more: bool = False) -> None:
        if not text.strip():
            return
        if more and self._reply is not None:
            self._reply.set_md(self._reply.md + text, self.look)
            return
        self._reply = _Reply(text, self.look, self)
        self._add(self._reply)

    def tool(self, name: str, arguments: dict[str, Any]) -> _Tool:
        args = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        item = _Tool(f"{name}({args[:120]}{'…' if len(args) > 120 else ''})", self.look, self)
        self._add(item)
        self._reply = None
        return item

    @staticmethod
    def tool_done(item: _Tool, output: str, error: bool) -> None:
        item.finish(output, error)

    def note(self, text: str, error: bool = False, rich: bool = False) -> None:
        self._add(_Note(text, self.look, self, error=error, rich=rich))
        self._reply = None

    def card(
        self,
        title: str,
        body: str,
        apply: Callable[[], str],
        applied: str = "",
        action: str = "Apply",
        kind: str = "",
    ) -> Qw.QPushButton:
        card = _Card(title, body, apply, applied, action, self.look, self, kind)
        self._add(card)
        self._reply = None
        return card.button

    def card_done(self, button: Qw.QPushButton, text: str = "Applied") -> None:
        if isinstance(entry := self._entry(button), _Card):
            entry.mark_done(text)

    def _entry(self, w: Qw.QWidget | None) -> Qw.QWidget | None:
        host = self.widget()
        while w is not None and w.parentWidget() is not host:
            w = w.parentWidget()
        return w

    @staticmethod
    def _plain(w: Qw.QWidget) -> str:
        return (
            str(w.plain())
            if hasattr(w, "plain")
            else (w.text() if isinstance(w, Qw.QLabel) else "")
        )  # type: ignore[attr-defined]

    def claim_audit(self, audit: dict[str, Any]) -> Qw.QFrame | None:
        if (checked := int(audit.get("checked") or 0)) <= 0:
            return None
        status, summary, matched = (
            str(audit.get("status") or "unverified"),
            str(audit.get("summary") or "").strip(),
            int(audit.get("matched") or 0),
        )
        flagged = audit.get("flagged") or []
        tip = (
            "\n".join(str(f.get("reason") or "") for f in flagged if isinstance(f, dict))
            if flagged
            else None
        )
        frame = cfg(
            Qw.QFrame(),
            objectName="claim_audit",
            property=("status", "verified" if status == "verified" else "warning"),
            toolTip=tip,
        )
        lbl = cfg(
            Qw.QLabel(
                f"{'✓' if status == 'verified' else '⚠'} {summary or f'{matched}/{checked} metrics verified'}"
            ),
            property=("tone", "ok" if status == "verified" else "warn"),
            font=self.look.font(self.look.small, bold=True),
        )
        hbox(lbl, None, parent=frame, margins=(8, 3, 8, 3), spacing=6)
        self._add(frame)
        return frame

    def toPlainText(self) -> str:  # noqa: N802
        return "\n\n".join(s for w in self.items() if (s := self._plain(w)).strip())

    def menu_for(self, label: Qw.QLabel | None = None) -> Qw.QMenu:
        menu, copy = Qw.QMenu(self), Qw.QApplication.clipboard().setText
        if label is not None and label.hasSelectedText():
            sel = (
                label.selectedText()
                .replace("\u2029", "\n")
                .replace("\u2028", "\n")
                .replace(ZWSP, "")
            )
            menu.addAction("Copy", lambda: copy(sel))
        if (entry := self._entry(label)) is not None:
            if hasattr(entry, "bare"):
                menu.addAction("Copy text", lambda: copy(entry.bare()))  # type: ignore[attr-defined]
            menu.addAction("Copy message", lambda: copy(self._plain(entry)))
        menu.addAction("Copy conversation", lambda: copy(self.toPlainText())).setEnabled(
            bool(self.items())
        )
        menu.addSeparator()
        menu.addAction("Find…", self.open_find).setShortcut(
            Qg.QKeySequence(Qg.QKeySequence.StandardKey.Find)
        )
        menu.addSeparator()
        for text, step in (("Larger text", 1), ("Smaller text", -1), ("Actual size", 0)):
            menu.addAction(text, lambda _c=False, s=step: self.zoom_by(s))
        return menu

    def contextMenuEvent(self, e: Any) -> None:  # noqa: N802
        self.menu_for(None).exec(e.globalPos())

    def _on_range(self, _lo: int, hi: int) -> None:
        if self._follow:
            self.verticalScrollBar().setValue(hi)
        self._place_floaters()

    def _on_value(self, value: int) -> None:
        self._follow = value >= self.verticalScrollBar().maximum() - 4
        self._place_floaters()

    def to_bottom(self) -> None:
        self._follow = True
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def _place_floaters(self) -> None:
        vp = self.viewport().geometry()
        self.to_end.move(
            vp.right() - self.to_end.width() - 10, vp.bottom() - self.to_end.height() - 8
        )
        self.to_end.setVisible(not self._follow)
        self.to_end.raise_()
        w = min(vp.width() - 16, 360)
        self.find_bar.setGeometry(vp.right() - w - 8, vp.top() + 6, w, 30)
        self.find_bar.raise_()

    def resizeEvent(self, e: Any) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._place_floaters()

    def open_find(self) -> None:
        self._place_floaters()
        self.find_bar.show()
        self.find_bar.edit.setFocus()
        self.find_bar.edit.selectAll()
        self.find_again(first=True)

    def close_find(self) -> None:
        self.find_bar.hide()
        self._deselect()
        self._hits, self._hit = [], -1

    def _find_hits(self, needle: str) -> list[tuple[Qw.QLabel, int, int]]:
        if not needle:
            return []
        hits, low, host = [], needle.lower(), self.widget()
        for entry in self.items():
            for lbl in [entry] if isinstance(entry, Qw.QLabel) else entry.findChildren(Qw.QLabel):
                if _put_away(lbl, host):
                    continue
                clean, breaks = [], []
                for ch in _label_text(lbl):
                    breaks.append(len(clean)) if ch == ZWSP else clean.append(ch)
                text = "".join(clean).lower()
                at = text.find(low)
                while at >= 0:
                    end = at + len(needle)
                    lo, hi = at + bisect_right(breaks, at), end + bisect_left(breaks, end)
                    hits.append((lbl, lo, hi - lo))
                    at = text.find(low, end)
        return hits

    def find_again(self, *, first: bool = False) -> None:
        self._deselect()
        self._hits = self._find_hits(self.find_bar.edit.text())
        self._hit = 0 if self._hits else -1
        self._show_hit()

    def find_step(self, step: int) -> None:
        if self._hits:
            self._hit = (self._hit + step) % len(self._hits)
            self._show_hit()

    def _deselect(self) -> None:
        if self._shown is not None:
            try:
                self._shown.setSelection(0, 0)
            except RuntimeError:
                pass
            self._shown = None

    def _show_hit(self) -> None:
        needle = self.find_bar.edit.text()
        if self._hit < 0:
            self.find_bar.count.setText("No matches" if needle else "")
            return
        self._deselect()
        lbl, at, n = self._hits[self._hit]
        lbl.setSelection(at, n)
        self._shown, self._follow = lbl, False
        self.ensureWidgetVisible(lbl, 0, 40)
        self.find_bar.count.setText(f"{self._hit + 1} of {len(self._hits)}")

    def zoom_by(self, step: int) -> None:
        if (z := 0.0 if step == 0 else max(-4.0, min(8.0, self.zoom + step))) != self.zoom:
            self.zoom = z
            Qc.QSettings("apai-sys", "normet-gui").setValue(ZOOM_KEY, z)
            self.restyle()

    def restyle(self) -> None:
        self.look = k = Look(self.zoom)
        self.setStyleSheet(sheet(k))
        room = self.viewport().width()
        for w in self.items():
            if isinstance(w, _You):
                w.fit(k, room)
            elif isinstance(w, (_Reply, _Tool, _Card, _Note)):
                w.restyle(k)
            elif isinstance(w, Qw.QLabel):
                w.setFont(k.font(k.small))
        self.working.restyle(k)
        self.restyled.emit(k)

    def follow_palette(self) -> None:
        if Look(self.zoom).key != self.look.key:
            self.restyle()

    def changeEvent(self, e: Any) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() in (Qc.QEvent.Type.PaletteChange, Qc.QEvent.Type.ApplicationPaletteChange):
            self.follow_palette()

    def wheelEvent(self, e: Any) -> None:  # noqa: N802
        if e.modifiers() & Qc.Qt.KeyboardModifier.ControlModifier:
            self.zoom_by(1 if e.angleDelta().y() > 0 else -1)
            return
        super().wheelEvent(e)
