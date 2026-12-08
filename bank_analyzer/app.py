"""Streamlit entry point for Bank Statement Analyzer.

Run with ``streamlit run app.py``. This file only decides which page to show;
the pages themselves live in ``ui/``:

    ui/auth_page.py      AuthPage: sign-in / sign-up, shown when nobody is signed in
    ui/dashboard.py      DashboardApp: sidebar, KPI row, tab container
    ui/tabs.py           DashboardTab (ABC) and one subclass per tab:
                         VisualAnalyticsTab, TransactionExplorerTab,
                         BudgetAnomaliesTab, RecurringTab
    ui/account_panel.py  AccountPanel: who is signed in, account settings, sign out
    ui/common.py         session keys, cookies, flash messages, language switch

Adding a tab = writing one subclass in ``ui/tabs.py`` and adding it to
``DashboardApp.tab_classes``. All data access goes through
:class:`modules.facade.BankAnalyzerFacade`.

There is no UI text in the code: every label comes from ``locales/<lang>.json``
through :class:`modules.i18n.Translator`. Category keys and transaction types
stay English in the data; the translator only changes how they are shown.

Fast first paint: the imports at the top of this file are light on purpose
(no pandas, no project modules). The page title and a loading spinner are
drawn first, and only then are the pages imported (pandas, plotly and the
whole project, about 2 s on the first run after ``streamlit run``). Without
this the browser showed an empty page for those seconds.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Optional

import streamlit as st

from modules.i18n import DEFAULT_LANGUAGE, Locale, LocaleRepository, Translator
from ui.state_keys import BASE_DIR, LANGUAGE_STATE_KEY, PENDING_LANGUAGE_KEY, USER_STATE_KEY

if TYPE_CHECKING:
    from modules.models import User

# Imported last by _import_pages(); once it is in sys.modules, so is the rest.
HEAVY_MODULE = "ui.dashboard"


@st.cache_resource
def load_locales() -> dict[str, Locale]:
    """Locale files, read once per server process instead of on every rerun.

    After editing a locale JSON, restart the app or press C (Clear cache)
    in the Streamlit menu to see the change.
    """
    return LocaleRepository(BASE_DIR / "locales").load_all()


def _import_pages() -> tuple[Any, Any, Any]:
    """The heavy imports. Slow only the first time; Python keeps them after that."""
    from ui.auth_page import AuthPage
    from ui.common import write_pending_cookie
    from ui.dashboard import DashboardApp

    return AuthPage, write_pending_cookie, DashboardApp


def main() -> None:
    # A new Translator per run (it holds the current language), but the
    # parsed files behind it are shared.
    locales = load_locales()
    # Apply a language switch asked for on the previous run (sign-in,
    # account settings) before anything is drawn. Done later, the page
    # title and the language radio's label stayed in the old language.
    pending = st.session_state.pop(PENDING_LANGUAGE_KEY, None)
    if pending in locales:
        st.session_state[LANGUAGE_STATE_KEY] = pending
    tr = Translator(locales)
    tr.language = st.session_state.get(LANGUAGE_STATE_KEY, DEFAULT_LANGUAGE)
    st.set_page_config(
        page_title=tr.t("app.page_title"),
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Created on every run so later elements keep the same positions
    # (see write_pending_cookie). Holds the title and spinner while the
    # pages load, and is emptied before the real page is drawn.
    shell = st.empty()
    if HEAVY_MODULE in sys.modules:
        pages = _import_pages()
    else:
        with shell.container():
            st.title(tr.t("app.title"))
            st.caption(tr.t("app.caption"))
            with st.spinner(tr.t("app.loading")):
                pages = _import_pages()
    shell.empty()
    AuthPage, write_pending_cookie, DashboardApp = pages

    write_pending_cookie()
    user: Optional[User] = st.session_state.get(USER_STATE_KEY)
    if user is None:
        auth_page = AuthPage(tr)
        user = auth_page.try_cookie_login()
        if user is None:
            auth_page.render()
            return
    DashboardApp(user, tr).run()


if __name__ == "__main__":
    main()
