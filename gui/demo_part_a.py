"""Run with: streamlit run gui/demo_part_a.py."""

import streamlit as st

from part_a_tab import render

st.set_page_config(page_title="Part A - Student grade prediction", layout="centered")
st.title("Part A - Numerical data (Regression)")
render()
