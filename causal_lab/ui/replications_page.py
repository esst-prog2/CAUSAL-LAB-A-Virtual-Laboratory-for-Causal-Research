"""
Replications: published results recomputed by the app's own estimators.

Three studies, one tab each:
1. Card & Krueger (1994), Table 3: the Guided Demo's cell-by-cell table.
2. LaLonde (1986) as re-analysed by Dehejia & Wahba (1999), Table 3: the
   NSW experiment and the PSID-1 comparison group.
3. Abadie, Diamond & Hainmueller (2010): California's Proposition 99.

Each row gives the published value with its place in the paper, the app's
value, and whether they agree to the printed digits. Every number comes
from utils/replications.py; none is typed in a text.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causal_lab.ui import style
from causal_lab.ui.demo_page import _replication_table, num
from causal_lab.ui.page_text import F, lang, references_caption
from causal_lab.utils import replications as rep


@st.cache_data(show_spinner=False)
def _lalonde():
    return rep.replicate_lalonde()


@st.cache_data(show_spinner=False)
def _prop99():
    return rep.replicate_prop99()


def render(L) -> None:
    st.title(L("nav.replications"))
    st.caption(L("rep.intro"))
    tabs = st.tabs([L("rep.tab.ck"), L("rep.tab.lalonde"), L("rep.tab.prop99")])
    with tabs[0]:
        st.markdown(L("rep.ck.design"))
        _replication_table(L)
        references_caption("demo_replication")
    with tabs[1]:
        _lalonde_tab(L)
    with tabs[2]:
        _prop99_tab(L)
    st.divider()
    st.markdown(L("rep.limits"))
    st.caption(L("rep.terms"))


# --------------------------------------------------------------------------
def _published_text(row: rep.Row, L) -> str:
    pub = row.published
    if pub.value is None:
        return f"« {pub.quote} »" if lang() == "fr" else f"“{pub.quote}”"
    if row.key == "p_value":
        return f"1/39 = {num(pub.value, pub.digits)}"
    return num(pub.value, pub.digits)


def _rows_table(rows: list[rep.Row], L) -> None:
    show_spec = any(r.paper_spec is not None for r in rows)
    records = []
    for r in rows:
        digits = max(r.published.digits, 2)
        record = {L("rep.col.quantity"): L(f"rep.row.{r.key}"),
                  L("rep.col.published"): _published_text(r, L),
                  L("rep.col.where"): r.published.where,
                  L("rep.col.ours"): num(r.ours, digits)}
        if show_spec:
            record[L("rep.col.paper_spec")] = "—" if r.paper_spec is None else num(r.paper_spec, digits)
        record[L("rep.col.status")] = L(f"rep.status.{r.status}")
        records.append(record)
    st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    counts = rep.agreement(rows)
    st.markdown(F("rep.agreement", total=len(rows), **counts))
    for note in dict.fromkeys(r.note for r in rows if r.note):
        st.caption(L(f"rep.note.{note}"))


def _lalonde_tab(L) -> None:
    res = _lalonde()
    rows = {r.key: r for r in res["rows"]}
    st.markdown(F("rep.lalonde.design", treated=res["n_treated"], control=res["n_control"], psid=res["n_psid"]))
    _rows_table(res["rows"], L)
    st.markdown(F("rep.lalonde.reading", benchmark=num(res["benchmark"], 0), naive=num(rows["psid_raw"].ours, 0),
                  nn=num(rows["psid_nn"].ours, 0), ipw=num(rows["psid_ipw"].ours, 0),
                  entropy=num(rows["psid_entropy"].ours, 0), dw=num(rows["psid_nn"].published.value, 0)))
    references_caption("replication_lalonde")


def _prop99_tab(L) -> None:
    res = _prop99()
    st.markdown(F("rep.prop99.design", donors=res["n_donors"], pre=res["pre_years"], post=res["post_years"]))
    _rows_table(res["rows"], L)

    st.subheader(L("rep.prop99.weights_title"))
    w = res["weights"]
    st.dataframe(pd.DataFrame({L("rep.col.state"): w.index,
                               L("rep.col.weight_paper"): [num(x, 3) for x in w["published"]],
                               L("rep.col.weight_ours"): [num(x, 3) for x in w["ours"]]}),
                 width="stretch", hide_index=True)
    st.caption(L("rep.prop99.weights_note"))

    paths = res["paths"]
    fig = go.Figure()
    fig.add_scatter(x=paths["period"], y=paths["treated"], name=L("rep.prop99.ca"),
                    line=dict(color=style.CATEGORICAL[0], width=2.5))
    fig.add_scatter(x=paths["period"], y=paths["synthetic"], name=L("rep.prop99.synth"),
                    line=dict(color=style.CATEGORICAL[1], width=2, dash="dash"))
    fig.add_vline(x=rep.PROP99_YEAR - 0.5, line_dash="dot", line_color=style.CATEGORICAL[5])
    fig.update_layout(title=L("rep.prop99.figure_title"), xaxis_title=L("rep.prop99.x"),
                      yaxis_title=L("rep.prop99.y"), height=380, margin=dict(t=50, b=40),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    references_caption("replication_prop99")
