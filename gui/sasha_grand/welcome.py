"""Presentation-only Sasha Grand entrance; no model or prediction imports."""
from pathlib import Path
from base64 import b64encode

import streamlit as st
from streamlit.components.v2 import component

ASSETS = Path(__file__).resolve().parent
ENTERED = "_sasha_grand_entered"

STYLE = """
<style>
.hero{background:linear-gradient(115deg,#27251f,#131714)!important;border:1px solid #806c49!important}
.hero .hero-kicker{color:#d8bc86!important;opacity:1!important}
.hero h1{color:#f3e8d5!important}
.hero p{color:#dfd5c4!important}
div[data-testid="stFormSubmitButton"] button[kind="primary"],
div[data-testid="stFormSubmitButton"] button {
 background:#b99a61!important;color:#151711!important;border-color:#b99a61!important;
}
div[data-testid="stFormSubmitButton"] button:hover{background:#e0c38e!important}
</style>
"""

def _enter():
    st.session_state[ENTERED] = True

def _return_to_entrance():
    st.session_state[ENTERED] = False

def render_welcome():
    st.markdown(STYLE, unsafe_allow_html=True)
    if ENTERED not in st.session_state:
        st.session_state[ENTERED] = False

    if st.query_params.get("skip_intro") == "1":
        st.session_state[ENTERED] = True

    if st.session_state[ENTERED]:
        st.sidebar.button("← Return to Sasha Grand", key="_sasha_grand_return", on_click=_return_to_entrance)
        return

    image = b64encode((ASSETS / "sasha_grand.jpg").read_bytes()).decode("ascii")
    css = (ASSETS / "welcome.css").read_text(encoding="utf-8").replace(
        "__HOTEL_IMAGE__", "data:image/jpeg;base64," + image
    )
    entrance = component(
        "sasha_grand_cinematic_entrance",
        html=(ASSETS / "welcome.html").read_text(encoding="utf-8"),
        css=css,
        js=(ASSETS / "welcome.js").read_text(encoding="utf-8"),
        isolate_styles=True,
    )
    result = entrance(key="_sasha_grand_entrance", on_enter_change=_enter)
    if getattr(result, "enter", None) and not st.session_state[ENTERED]:
        _enter()
        st.rerun()
