"""UI localisation (English / Chinese): wraps Qt text setters/getters while keeping English internally."""

from __future__ import annotations

import atexit
import os
import re
from collections.abc import Callable
from functools import cache, lru_cache
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

LANGUAGES: dict[str, str] = {"en": "English", "zh": "中文"}
CHOICES, PREF = ("system",) + tuple(LANGUAGES), "ui_language"
_EN, _KEEP, _ELIDE, _CELLS = "normetEn_", "normetKeepText", "normetElide", "normetCells"
_ITEM_ROLE, _LONGEST = Qc.Qt.ItemDataRole.UserRole + 0x2E1, 6000
_state: dict[str, Any] = {"lang": "en", "installed": False, "filter": None, "translator": None}
_listeners: list[Callable[[str], None]] = []
_missed: set[str] = set()
_orig: dict[str, Callable] = {}


def _settings() -> Qc.QSettings:
    return Qc.QSettings("apai-sys", "normet-gui")


def pref(key: str, default: Any = None) -> Any:
    return _settings().value(key, default)


def set_pref(key: str, value: Any) -> None:
    _settings().setValue(key, value)


def system_language() -> str:
    langs = Qc.QLocale.system().uiLanguages() or [Qc.QLocale.system().name()]
    return "zh" if str(langs[0]).lower().startswith("zh") else "en"


def choice() -> str:
    return c if (c := pref(PREF, "system")) in CHOICES else "system"


def resolve(c: str | None = None) -> str:
    if c is None and (forced := os.environ.get("NORMET_UI_LANGUAGE")) in LANGUAGES:
        return forced
    c = choice() if c is None else c
    return system_language() if c == "system" else c


def language() -> str:
    return _state["lang"]


def on_change(f: Callable[[str], None]) -> None:
    _listeners.append(f)


@cache
def _catalogue(lang: str):
    from ._i18n import build_catalogue

    if lang == "zh":
        from . import ui_zh

        return build_catalogue(ui_zh.TEXTS, ui_zh.INNER, ui_zh.DATE_PARTS, sentences=False)
    return build_catalogue({})


_LETTERS, _LETTER = re.compile(r"[A-Za-z]{2}"), re.compile(r"[A-Za-z]")
_TAG, _ENTITY, _CJK = (
    re.compile(r"<[A-Za-z/][^>]*>"),
    re.compile(r"&(?:#x?[0-9A-Fa-f]+|[a-z]+);"),
    re.compile(r"[\u4e00-\u9fff]"),
)
_SPACES, _JOINS, _NOTE = (
    re.compile(r"^(\s*)(.*?)(\s*)$", re.S),
    ("\n", " | ", " · ", " → ", " — "),
    re.compile(r"^(.*?\S)\s*(\([^()]*\))$", re.S),
)
_SENTENCE = re.compile(
    r"(?<=[a-z0-9)%\]])(?<!\bSt)(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bFig)(?<!\bNo)\. (?=[A-Z(])"
)


@lru_cache(maxsize=1 << 16)
def _translate(text: str, lang: str) -> str | None:
    from ._i18n import translate

    cat = _catalogue(lang)
    lead, core, trail = _SPACES.match(text).groups()  # type: ignore[union-attr]
    if (exact := cat[0].get(" ".join(core.split()))) is not None:
        return lead + exact + trail
    if not core or not _LETTER.search(core):
        return None
    if (got := translate(core, lang, cat)) is not None:
        if "\n" in core and "\n" not in got:
            got = _in_parts(core, lang, cat) or got
        return lead + got + trail
    if _TAG.search(core) or _ENTITY.search(core):
        return None if (out := _html(core, lang)) is None else lead + out + trail
    got = (
        _in_parts(core, lang, cat)
        or _with_note(core, lang, cat)
        or _sentences(core, lang, cat)
        or _label_head(core, lang, cat)
    )
    return None if got is None else lead + got + trail


def _html(page: str, lang: str) -> str | None:
    import html as _h

    from ._i18n import NOT_PROSE, tag_name
    from ._i18n import TAG_SPLIT as PIECES

    pieces, skip, changed = PIECES.split(page), 0, False
    for i, piece in enumerate(pieces):
        if piece.startswith("<"):
            if tag_name(piece) in NOT_PROSE:
                skip += -1 if piece.startswith("</") else 1
            continue
        if skip > 0 or not _LETTERS.search(piece):
            continue
        plain = _h.unescape(piece)
        if (got := _translate(plain, lang)) is None:
            if _AUDIT and not _CJK.search(plain):
                _missed.add(" ".join(plain.split()))
            continue
        pieces[i], changed = _h.escape(got, quote=False), True
    return "".join(pieces) if changed else None


def _with_note(text: str, lang: str, cat) -> str | None:
    from ._i18n import translate

    if not (m := _NOTE.match(text)):
        return None
    head, note = m.groups()
    th, tn = (
        translate(head, lang, cat) or _in_parts(head, lang, cat, (" — ",)),
        translate(note, lang, cat),
    )
    return None if th is None and tn is None else (th or head) + (tn or " " + note)


def _label_head(text: str, lang: str, cat) -> str | None:
    from ._i18n import translate

    if not text.endswith(":") or text.endswith("::"):
        return None
    name = text[:-1].rstrip()
    got = translate(name, lang, cat) or translate(name + ".", lang, cat)
    return None if got is None else got.rstrip("。.") + "："


def _sentences(text: str, lang: str, cat) -> str | None:
    from ._i18n import translate

    if len(parts := _SENTENCE.split(text)) < 2:
        return None
    done, any_done = [], False
    for i, part in enumerate(parts):
        whole = part if i == len(parts) - 1 else part + "."
        t = translate(whole, lang, cat) or _in_parts(whole, lang, cat, (" · ",))
        if t is None and _AUDIT and _LETTERS.search(whole):
            _missed.add(" ".join(whole.split()))
        any_done |= t is not None
        done.append(t if t is not None else whole)
    if not any_done:
        return None
    out = done[0]
    for d in done[1:]:
        out += d if out.endswith(("。", "；", "）")) else " " + d
    return out


def _in_parts(text: str, lang: str, cat, joins=_JOINS) -> str | None:
    from ._i18n import translate

    for k, join in enumerate(joins):
        if join not in text:
            continue
        parts, done = text.split(join), []
        for whole in parts:
            pre, part, post = _SPACES.match(whole).groups() if join == "\n" else ("", whole, "")  # type: ignore[union-attr]
            if _LETTERS.search(part):
                t = (
                    translate(part, lang, cat)
                    or _in_parts(part, lang, cat, joins[k + 1 :])
                    or _with_note(part, lang, cat)
                    or _label_head(part, lang, cat)
                )
                if t is None and _AUDIT and join != " — ":
                    _missed.add(" ".join(part.split()))
            else:
                t = part
            done.append(pre + (part if t is None else t) + post)
        return join.join(done) if done != parts else None
    return None


def tr(text, lang: str | None = None):
    """Translate *text* into the active language (or *lang*), falling back to *text*."""
    lang = lang or _state["lang"]
    if lang == "en" or not isinstance(text, str) or not text or len(text) > _LONGEST:
        return text
    if (got := _translate(text, lang)) is None:
        if (
            _AUDIT
            and _LETTERS.search(text)
            and not _TAG.search(text)
            and not _CJK.search(text)
            and not any(j in text for j in _JOINS[:3])
        ):
            _missed.add(" ".join(text.split()))
        return text
    return got


_AUDIT = os.environ.get("NORMET_UI_AUDIT")
if _AUDIT:

    def _write_audit() -> None:
        try:
            old = set()
            if os.path.exists(_AUDIT):
                with open(_AUDIT, encoding="utf-8") as fh:
                    old = {ln.rstrip("\n") for ln in fh if ln.strip()}
            with open(_AUDIT, "w", encoding="utf-8") as fh:
                fh.write("\n".join(sorted(old | _missed)) + "\n")
        except OSError:
            pass

    atexit.register(_write_audit)


def _keep(obj) -> bool:
    try:
        return bool(obj.property(_KEEP))
    except RuntimeError:
        return True


def _english(obj, key: str, shown):
    if not isinstance(shown, str):
        return shown
    kept = obj.property(_EN + key)
    return (
        kept[0]
        if isinstance(kept, (list, tuple)) and len(kept) == 2 and kept[1] == shown
        else shown
    )


def _note(obj, key: str, en: str, shown: str) -> None:
    if en != shown:
        obj.setProperty(_EN + key, [en, shown])
    elif obj.property(_EN + key) is not None:
        obj.setProperty(_EN + key, None)


def _write(obj, key: str, get: Callable, put: Callable) -> None:
    if not isinstance(shown := get(obj), str):
        return
    en = _english(obj, key, shown)
    new = _elided(obj, tr(en)) if key == "text" else tr(en)
    if new != shown:
        put(obj, new)
    _note(obj, key, en, new)


def _elided(w, text: str) -> str:
    width = w.property(_ELIDE) if isinstance(w, Qw.QWidget) else None
    if not width:
        return text
    w.ensurePolished()
    return w.fontMetrics().elidedText(text, Qc.Qt.TextElideMode.ElideRight, int(width))


def set_elided(w, text: str, width: int) -> None:
    """Set translated text elided to *width* pixels while preserving English in w.text()."""
    w.setProperty(_ELIDE, int(width))
    shown = _elided(w, tr(text))
    put = _orig.get("QLabel.setText" if isinstance(w, Qw.QLabel) else "QAbstractButton.setText")
    (put or type(w).setText)(w, shown)
    _note(w, "text", text, shown)


def translate_cells(table) -> None:
    table.setProperty(_CELLS, True)
    _cells(table)


def _cells(w) -> None:
    if (t0 := _orig.get("QTableWidgetItem.text")) is None:
        return
    for r in range(w.rowCount()):
        for c in range(w.columnCount()):
            if (it := w.item(r, c)) is None:
                continue
            en = it.data(_ITEM_ROLE)
            en = en if isinstance(en, str) else t0(it)
            it.setData(_ITEM_ROLE, en)
            if (new := tr(en)) != t0(it):
                it.setText(new)


def _wrap_text(cls, setter: str, getter: str | None, key: str) -> None:
    s0 = getattr(cls, setter)
    _orig[f"{cls.__name__}.{setter}"] = s0

    def put(self, text, *a, **kw):
        if isinstance(text, str) and not _keep(self):
            shown = tr(text)
            _note(self, key, text, shown)
            return s0(self, shown, *a, **kw)
        return s0(self, text, *a, **kw)

    put.__name__ = setter
    setattr(cls, setter, put)
    if getter:
        g0 = getattr(cls, getter)
        _orig[f"{cls.__name__}.{getter}"] = g0

        def get(self, *a, **kw):
            return _english(self, key, g0(self, *a, **kw))

        get.__name__ = getter
        setattr(cls, getter, get)


def _wrap_combo() -> None:
    c = Qw.QComboBox
    add0, ins0, set0, txt0, cur0, find0, setcur0 = (
        c.addItem,
        c.insertItem,
        c.setItemText,
        c.itemText,
        c.currentText,
        c.findText,
        c.setCurrentText,
    )
    _orig.update({"QComboBox.itemText": txt0, "QComboBox.setItemText": set0})

    def _mark(self, i, en):
        self.setItemData(i, en if en != txt0(self, i) else None, _ITEM_ROLE)

    def _str_at(a):
        return (
            0
            if a and isinstance(a[0], str)
            else (1 if len(a) > 1 and isinstance(a[1], str) else None)
        )

    def addItem(self, *a, **kw):
        if (at := _str_at(a)) is None or _keep(self):
            return add0(self, *a, **kw)
        a, en = list(a), a[at]
        a[at] = tr(en)
        add0(self, *a, **kw)
        _mark(self, self.count() - 1, en)

    def addItems(self, texts):
        for t in texts:
            addItem(self, t)

    def insertItem(self, index, *a, **kw):
        if (at := _str_at(a)) is None or _keep(self):
            return ins0(self, index, *a, **kw)
        a, en, n = list(a), a[at], self.count()
        a[at] = tr(en)
        ins0(self, index, *a, **kw)
        _mark(self, min(index, n) if index >= 0 else n, en)

    def insertItems(self, index, texts):
        for k, t in enumerate(texts):
            insertItem(self, index + k if index >= 0 else -1, t)

    def setItemText(self, i, text):
        if _keep(self):
            return set0(self, i, text)
        set0(self, i, tr(text))
        _mark(self, i, text)

    def itemText(self, i):
        return en if isinstance(en := self.itemData(i, _ITEM_ROLE), str) else txt0(self, i)

    def currentText(self):
        return (
            itemText(self, i)
            if (i := self.currentIndex()) >= 0 and cur0(self) == txt0(self, i)
            else cur0(self)
        )

    def findText(
        self, text, flags=Qc.Qt.MatchFlag.MatchExactly | Qc.Qt.MatchFlag.MatchCaseSensitive
    ):
        return next(
            (i for i in range(self.count()) if self.itemData(i, _ITEM_ROLE) == text),
            find0(self, text, flags),
        )

    def setCurrentText(self, text):
        i = findText(self, text)
        self.setCurrentIndex(i) if i >= 0 and isinstance(
            self.itemData(i, _ITEM_ROLE), str
        ) else setcur0(self, text)

    for f in (
        addItem,
        addItems,
        insertItem,
        insertItems,
        setItemText,
        itemText,
        currentText,
        findText,
        setCurrentText,
    ):
        setattr(c, f.__name__, f)
    for name, get in (
        ("currentTextChanged", lambda box, t: box.currentText()),
        ("textActivated", _item_english),
        ("textHighlighted", _item_english),
    ):
        setattr(c, name, _EnglishSignal(c.__dict__[name], get))


def _item_english(box, shown):
    for i in range(box.count()):
        if _orig["QComboBox.itemText"](box, i) == shown:
            return en if isinstance(en := box.itemData(i, _ITEM_ROLE), str) else shown
    return shown


def _takes_argument(slot) -> bool:
    import inspect

    try:
        params = inspect.signature(slot).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        p.kind in (p.VAR_POSITIONAL, p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
    )


class _EnglishSignal:
    def __init__(self, signal, english):
        self.signal, self.english = signal, english

    def __get__(self, box, owner=None):
        return (
            self.signal
            if box is None
            else _BoundEnglish(box, self.signal.__get__(box, owner), self.english)
        )

    def __set__(self, box, value):
        pass


class _BoundEnglish:
    def __init__(self, box, raw, english):
        self.box, self.raw, self.english = box, raw, english

    def connect(self, slot, *a, **kw):
        if not callable(slot) or hasattr(slot, "emit"):
            return self.raw.connect(slot, *a, **kw)
        box, english, takes = self.box, self.english, _takes_argument(slot)

        def relay(text, _slot=slot):
            return _slot(english(box, text)) if takes else _slot()

        box.__dict__.setdefault("_normet_relays", {})[(id(self.raw), slot)] = relay
        return self.raw.connect(relay, *a, **kw)

    def disconnect(self, slot=None):
        return (
            self.raw.disconnect()
            if slot is None
            else self.raw.disconnect(
                self.box.__dict__.get("_normet_relays", {}).pop((id(self.raw), slot), slot)
            )
        )

    def emit(self, *a):
        return self.raw.emit(*a)


def _wrap_tabs(cls) -> None:
    add0, ins0, set0, get0 = cls.addTab, cls.insertTab, cls.setTabText, cls.tabText
    _orig.update({f"{cls.__name__}.setTabText": set0, f"{cls.__name__}.tabText": get0})

    def _kept(self) -> dict[str, str]:
        return dict(d) if isinstance(d := self.property(_EN + "tabs"), dict) else {}

    def _remember(self, en, shown):
        if en != shown:
            d = _kept(self)
            d[shown] = en
            self.setProperty(_EN + "tabs", d)

    def _patch(self, a):
        if (at := next((i for i in range(len(a)) if isinstance(a[i], str)), None)) is None or _keep(
            self
        ):
            return a
        a, en = list(a), a[at]
        a[at] = tr(en)
        _remember(self, en, a[at])
        return a

    def addTab(self, *a):
        return add0(self, *_patch(self, a))

    def insertTab(self, index, *a):
        return ins0(self, index, *_patch(self, a))

    def setTabText(self, i, text):
        if isinstance(text, str) and not _keep(self):
            shown = tr(text)
            _remember(self, text, shown)
            return set0(self, i, shown)
        return set0(self, i, text)

    def tabText(self, i):
        return _kept(self).get(shown := get0(self, i), shown)

    for f in (addTab, insertTab, setTabText, tabText):
        setattr(cls, f.__name__, f)


def _wrap_items() -> None:
    t0 = Qw.QTableWidgetItem.text
    _orig["QTableWidgetItem.text"] = t0

    def text(self):
        return en if isinstance(en := self.data(_ITEM_ROLE), str) else t0(self)

    Qw.QTableWidgetItem.text = text


def _wrap_headers() -> None:
    def _labels(f, item_of):
        def put(self, labels):
            labels = list(labels)
            if _keep(self) or _state["lang"] == "en":
                return f(self, labels)
            f(self, [tr(x) for x in labels])
            for i, en in enumerate(labels):
                if (it := item_of(self, i)) is not None:
                    it.setData(_ITEM_ROLE, en)

        put.__name__ = f.__name__
        return put

    Qw.QTableWidget.setHorizontalHeaderLabels = _labels(
        Qw.QTableWidget.setHorizontalHeaderLabels, lambda s, i: s.horizontalHeaderItem(i)
    )
    Qw.QTableWidget.setVerticalHeaderLabels = _labels(
        Qw.QTableWidget.setVerticalHeaderLabels, lambda s, i: s.verticalHeaderItem(i)
    )
    h0 = Qw.QTreeWidget.setHeaderLabels

    def tree_put(self, labels):
        labels = list(labels)
        if _keep(self) or _state["lang"] == "en":
            return h0(self, labels)
        h0(self, [tr(x) for x in labels])
        for i, en in enumerate(labels):
            self.headerItem().setData(i, _ITEM_ROLE, en)

    tree_put.__name__ = "setHeaderLabels"
    Qw.QTreeWidget.setHeaderLabels = tree_put


def _wrap_menu_title() -> None:
    t0, g0 = Qw.QMenu.setTitle, Qw.QMenu.title
    _orig.update({"QMenu.setTitle": t0, "QMenu.title": g0})

    def setTitle(self, text):
        if isinstance(text, str) and not _keep(self):
            shown = tr(text)
            _note(self.menuAction(), "text", text, shown)
            return t0(self, shown)
        return t0(self, text)

    def title(self):
        return _english(self.menuAction(), "text", g0(self))

    Qw.QMenu.setTitle, Qw.QMenu.title = setTitle, title


def _wrap_menus() -> None:
    for cls in (Qw.QMenu, Qw.QMenuBar, Qw.QToolBar):
        a0 = cls.addAction

        def addAction(self, *a, _a0=a0, **kw):
            act = _a0(self, *a, **kw)
            if isinstance(act, Qg.QAction) and not _keep(self):
                _action(act)
            return act

        cls.addAction = addAction
    for cls in (Qw.QMenu, Qw.QMenuBar):
        m0 = cls.addMenu

        def addMenu(self, *a, _m0=m0):
            menu = _m0(self, *a)
            if isinstance(menu, Qw.QMenu):
                _action(menu.menuAction())
            return menu

        cls.addMenu = addMenu
    s0 = Qw.QMenu.addSection

    def addSection(self, *a):
        a = list(a)
        if (
            at := next((i for i in range(len(a)) if isinstance(a[i], str)), None)
        ) is not None and not _keep(self):
            a[at] = tr(a[at])
        return s0(self, *a)

    Qw.QMenu.addSection = addSection


def panel_caption(caption: str) -> str:
    return tr(caption, system_language())


def _wrap_dialog_statics() -> None:
    for name in ("information", "warning", "critical", "question", "about"):
        f0 = getattr(Qw.QMessageBox, name)

        def box(*a, _f0=f0, **kw):
            return _f0(
                *(tr(x) if isinstance(x, str) else x for x in a),
                **{
                    k: (tr(v) if isinstance(v, str) and k in ("title", "text") else v)
                    for k, v in kw.items()
                },
            )

        setattr(Qw.QMessageBox, name, staticmethod(box))
    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
        f0 = getattr(Qw.QFileDialog, name)

        def ask(parent=None, caption="", *a, _f0=f0, **kw):
            if "caption" in kw:
                kw["caption"] = panel_caption(kw["caption"])
                return _f0(parent, *a, **kw)
            return _f0(parent, panel_caption(caption), *a, **kw)

        setattr(Qw.QFileDialog, name, staticmethod(ask))
    for name in ("getText", "getInt", "getDouble", "getItem", "getMultiLineText"):
        f0 = getattr(Qw.QInputDialog, name)

        def ask_value(parent, title, label, *a, _f0=f0, **kw):
            return _f0(parent, tr(title), tr(label), *a, **kw)

        setattr(Qw.QInputDialog, name, staticmethod(ask_value))


_WRAPPED_TEXTS: tuple[tuple[type, str, str, str, bool], ...] = (
    (Qw.QLabel, "setText", "text", "text", True),
    (Qw.QAbstractButton, "setText", "text", "text", True),
    (Qw.QMessageBox, "setText", "text", "text", False),
    (Qw.QMessageBox, "setInformativeText", "informativeText", "info", False),
    (Qg.QAction, "setText", "text", "text", False),
    (Qg.QAction, "setToolTip", "toolTip", "tip", False),
    (Qg.QAction, "setStatusTip", "statusTip", "status", False),
    (Qg.QAction, "setIconText", "iconText", "icon", False),
    (Qw.QGroupBox, "setTitle", "title", "group", True),
    (Qw.QLineEdit, "setPlaceholderText", "placeholderText", "placeholder", True),
    (Qw.QTextEdit, "setPlaceholderText", "placeholderText", "placeholder", True),
    (Qw.QPlainTextEdit, "setPlaceholderText", "placeholderText", "placeholder", True),
    (Qw.QWidget, "setToolTip", "toolTip", "tip", True),
    (Qw.QWidget, "setStatusTip", "statusTip", "status", True),
    (Qw.QWidget, "setWindowTitle", "windowTitle", "title", True),
    (Qw.QStatusBar, "showMessage", "currentMessage", "message", False),
    (Qw.QProgressDialog, "setLabelText", "labelText", "label", False),
    (Qw.QSpinBox, "setSuffix", "suffix", "suffix", True),
    (Qw.QSpinBox, "setPrefix", "prefix", "prefix", True),
    (Qw.QDoubleSpinBox, "setSuffix", "suffix", "suffix", True),
    (Qw.QDoubleSpinBox, "setPrefix", "prefix", "prefix", True),
    (Qw.QAbstractSpinBox, "setSpecialValueText", "specialValueText", "special", True),
)
_TEXTS = [
    (cls, key, f"{cls.__name__}.{g}", f"{cls.__name__}.{s}")
    for cls, s, g, key, walk in _WRAPPED_TEXTS
    if walk
]


def _wrap_all() -> None:
    for cls, setter, getter, key, _ in _WRAPPED_TEXTS:
        _wrap_text(cls, setter, getter, key)
    _wrap_menu_title()
    _wrap_combo()
    for cls in (Qw.QTabWidget, Qw.QTabBar):
        _wrap_tabs(cls)
    _wrap_headers()
    _wrap_items()
    _wrap_menus()
    _wrap_dialog_statics()
    b0 = Qw.QDialogButtonBox.addButton

    def addButton(self, *a):
        a = list(a)
        if a and isinstance(a[0], str) and not _keep(self):
            en = a[0]
            a[0] = tr(en)
            if (button := b0(self, *a)) is not None:
                _note(button, "text", en, a[0])
            return button
        return b0(self, *a)

    Qw.QDialogButtonBox.addButton = addButton


def _action(act: Qg.QAction) -> None:
    for key, g, s in (
        ("text", "QAction.text", "QAction.setText"),
        ("tip", "QAction.toolTip", "QAction.setToolTip"),
        ("status", "QAction.statusTip", "QAction.setStatusTip"),
    ):
        if key == "tip" and _orig[g](act) == _orig["QAction.text"](act).replace("&", ""):
            continue
        _write(act, key, _orig[g], _orig[s])


def _widget(w: Qw.QWidget) -> None:
    if _keep(w):
        return
    dock_act_en = None
    if isinstance(w, Qw.QDockWidget) and not _keep(act := w.toggleViewAction()):
        dock_act_en = _english(act, "text", _orig["QAction.text"](act))
    for cls, key, g, s in _TEXTS:
        if isinstance(w, cls) and (key != "title" or w.isWindow() or isinstance(w, Qw.QDockWidget)):
            _write(w, key, _orig[g], _orig[s])
    if dock_act_en is not None:
        act, shown = w.toggleViewAction(), tr(dock_act_en)
        if _orig["QAction.text"](act) != shown:
            _orig["QAction.setText"](act, shown)
        _note(act, "text", dock_act_en, shown)
    if isinstance(w, Qw.QComboBox) and not w.isEditable():
        for i in range(w.count()):
            shown = _orig["QComboBox.itemText"](w, i)
            en = raw if isinstance(raw := w.itemData(i, _ITEM_ROLE), str) else shown
            new = tr(en)
            w.setItemData(i, None if en == new else en, _ITEM_ROLE)
            if new != shown:
                _orig["QComboBox.setItemText"](w, i, new)
    if isinstance(w, Qw.QTabBar):
        get0, set0 = _orig["QTabBar.tabText"], _orig["QTabBar.setTabText"]
        kept = dict(d) if isinstance(d := w.property(_EN + "tabs"), dict) else {}
        owner = w.parent() if isinstance(w.parent(), Qw.QTabWidget) else None
        if owner is not None and isinstance(more := owner.property(_EN + "tabs"), dict):
            kept.update(more)
        fresh = {}
        for i in range(w.count()):
            shown = get0(w, i)
            en = kept.get(shown, shown)
            if (new := tr(en)) != shown:
                set0(w, i, new)
            if new != en:
                fresh[new] = en
        w.setProperty(_EN + "tabs", fresh or None)
        if owner is not None:
            owner.setProperty(_EN + "tabs", fresh or None)
    if isinstance(w, (Qw.QTableWidget, Qw.QTreeWidget)):
        _headers(w)
    if isinstance(w, Qw.QTableWidget) and w.property(_CELLS):
        _cells(w)
    if isinstance(w, Qw.QMenu):
        _action(w.menuAction())
    for act in w.actions():
        _action(act)


def _headers(w) -> None:
    if isinstance(w, Qw.QTableWidget):
        for it in [w.horizontalHeaderItem(i) for i in range(w.columnCount())] + [
            w.verticalHeaderItem(i) for i in range(w.rowCount())
        ]:
            if it is None:
                continue
            shown = _orig["QTableWidgetItem.text"](it)
            en = raw if isinstance(raw := it.data(_ITEM_ROLE), str) else shown
            if (new := tr(en)) != shown:
                it.setText(new)
            it.setData(_ITEM_ROLE, en if en != new else None)
    else:
        it = w.headerItem()
        for i in range(w.columnCount()):
            shown = it.text(i)
            en = raw if isinstance(raw := it.data(i, _ITEM_ROLE), str) else shown
            if (new := tr(en)) != shown:
                it.setText(i, new)
            it.setData(i, _ITEM_ROLE, en if en != new else None)


class _Polish(Qc.QObject):
    def eventFilter(self, obj, ev):
        if (t := ev.type()) == Qc.QEvent.Type.Polish and isinstance(obj, Qw.QWidget):
            _widget(obj)
        elif t == Qc.QEvent.Type.Show and isinstance(obj, Qw.QMenu):
            for act in obj.actions():
                _action(act)
        return False


def _words(s: str, lang: str) -> str:
    return s if "$" in s or not _LETTERS.search(s) else tr(s, lang)


@cache
def translating_formatter():
    from matplotlib.ticker import Formatter

    class Translating(Formatter):
        def __init__(self, inner, lang):
            self.inner, self.lang = inner, lang

        def __call__(self, x, pos=None):
            return _words(self.inner(x, pos), self.lang)

        def format_ticks(self, values):
            return [_words(s, self.lang) for s in self.inner.format_ticks(values)]

        def get_offset(self):
            return _words(self.inner.get_offset(), self.lang)

        def set_axis(self, axis):
            super().set_axis(axis)
            self.inner.set_axis(axis)

        def set_locs(self, locs):
            self.inner.set_locs(locs)

        def format_data_short(self, value):
            return self.inner.format_data_short(value)

    return Translating


def figure_texts(fig, lang: str | None = None) -> None:
    """Translate Matplotlib figure text artists and tick formatters into *lang*."""
    lang = lang or _state["lang"]
    if lang == "en" and getattr(fig, "_normet_lang", "en") == "en":
        return
    from matplotlib.text import Text

    from ._i18n import figure_font

    font = figure_font(lang) if lang != "en" else None
    if lang != "en" and font is None:
        lang = "en"
    translating = translating_formatter()
    for t in fig.findobj(Text):
        shown, kept = t.get_text(), getattr(t, "_normet_en", None)
        en = kept[0] if kept and kept[1] == shown else shown
        if not en or not en.strip() or not _LETTERS.search(re.sub(r"\$[^$]*\$", "", en)):
            continue
        new = tr(en, lang) if lang != "en" else en
        if new != en and "$" in new:
            from normet.viz.style import plain

            new = plain(new)
        if new != shown:
            t.set_text(new)
        t._normet_en = (en, new) if new != en else None
        if font and new != en and font not in (fams := list(t.get_fontfamily())):
            t.set_fontfamily([*fams, font])
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for get, put in (
                (axis.get_major_formatter, axis.set_major_formatter),
                (axis.get_minor_formatter, axis.set_minor_formatter),
            ):
                f = get()
                if lang == "en" and isinstance(f, translating):
                    put(f.inner)
                elif lang != "en" and not isinstance(f, translating):
                    put(translating(f, lang))
            if font:
                labels = axis.get_ticklabels(which="both")
                fams = list(labels[0].get_fontfamily()) if labels else ["sans-serif"]
                if font not in fams:
                    axis.set_tick_params(which="both", labelfontfamily=[*fams, font])
                if font not in (off := list(axis.offsetText.get_fontfamily())):
                    axis.offsetText.set_fontfamily([*off, font])
    fig._normet_lang = lang


def _qt_translator(lang: str) -> None:
    app = Qw.QApplication.instance()
    if (old := _state["translator"]) is not None:
        app.removeTranslator(old)
        _state["translator"] = None
    if lang == "en":
        return
    import PySide6

    t = Qc.QTranslator(app)
    for path in (
        Qc.QLibraryInfo.path(Qc.QLibraryInfo.LibraryPath.TranslationsPath),
        os.path.join(os.path.dirname(PySide6.__file__), "Qt", "translations"),
    ):
        if t.load(
            Qc.QLocale(Qc.QLocale.Language.Chinese, Qc.QLocale.Country.China), "qtbase", "_", path
        ):
            app.installTranslator(t)
            _state["translator"] = t
            return


def _filter(on: bool) -> None:
    app = Qw.QApplication.instance()
    if on and _state["filter"] is None:
        _state["filter"] = _Polish(app)
        app.installEventFilter(_state["filter"])
    elif not on and _state["filter"] is not None:
        app.removeEventFilter(_state["filter"])
        _state["filter"] = None


def set_language(code: str) -> None:
    if code not in LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(LANGUAGES)}, not {code!r}")
    _state["lang"] = code
    _qt_translator(code)
    _filter(code != "en")
    for w in Qw.QApplication.allWidgets():
        try:
            _widget(w)
        except RuntimeError:
            continue
    for f in list(_listeners):
        f(code)


def set_choice(c: str) -> None:
    if c not in CHOICES:
        raise ValueError(f"choice must be one of {', '.join(CHOICES)}, not {c!r}")
    set_pref(PREF, c)
    set_language(resolve(c))


_MAC_WRITTEN = (("zh-Hans", "en"), ("en", "zh-Hans"))


def mac_follow_system() -> bool:
    import sys

    if (
        sys.platform != "darwin"
        or not getattr(sys, "frozen", False)
        or os.environ.get("NORMET_UI_LANGUAGE") in LANGUAGES
    ):
        return False
    try:
        import ctypes
        import ctypes.util

        cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        vp, cp, ul, lg, u32, bl = (
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ulong,
            ctypes.c_long,
            ctypes.c_uint32,
            ctypes.c_bool,
        )
        for name, res, args in (
            ("CFStringCreateWithCString", vp, [vp, cp, u32]),
            ("CFPreferencesCopyAppValue", vp, [vp, vp]),
            ("CFGetTypeID", ul, [vp]),
            ("CFArrayGetTypeID", ul, []),
            ("CFArrayGetCount", lg, [vp]),
            ("CFArrayGetValueAtIndex", vp, [vp, lg]),
            ("CFStringGetCString", bl, [vp, cp, lg, u32]),
            ("CFPreferencesSetAppValue", None, [vp, vp, vp]),
            ("CFPreferencesAppSynchronize", None, [vp]),
            ("CFRelease", None, [vp]),
        ):
            fn = getattr(cf, name)
            if res is not None:
                fn.restype = res
            if args:
                fn.argtypes = args
        utf8 = 0x08000100
        key, app = (
            cf.CFStringCreateWithCString(None, b"AppleLanguages", utf8),
            vp.in_dll(cf, "kCFPreferencesCurrentApplication"),
        )
        if not (value := cf.CFPreferencesCopyAppValue(key, app)):
            return False
        held = []
        if cf.CFGetTypeID(value) == cf.CFArrayGetTypeID():
            buf = ctypes.create_string_buffer(64)
            for i in range(cf.CFArrayGetCount(value)):
                if cf.CFStringGetCString(cf.CFArrayGetValueAtIndex(value, i), buf, 64, utf8):
                    held.append(buf.value.decode())
        cf.CFRelease(value)
        if tuple(held) not in _MAC_WRITTEN:
            return False
        cf.CFPreferencesSetAppValue(key, None, app)
        cf.CFPreferencesAppSynchronize(app)
        return True
    except (OSError, AttributeError, ValueError):
        return False


def install(app: Qw.QApplication | None = None) -> None:
    if not _state["installed"]:
        _wrap_all()
        _state["installed"] = True
    set_language(resolve())
    mac_follow_system()
