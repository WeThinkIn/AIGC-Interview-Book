"""Run: streamlit run examples/ui_streamlit.py"""

import streamlit as st

st.title("文本长度演示")
with st.form("request"):
    text = st.text_area("文本", max_chars=2048)
    submitted = st.form_submit_button("计算")
if submitted:
    st.session_state["characters"] = len(text)
if "characters" in st.session_state:
    st.metric("Unicode 码点数", st.session_state["characters"])
