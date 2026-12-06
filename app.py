"""Streamlit entry point: `streamlit run app.py`."""

import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import streamlit as st  # noqa: E402

from btc15m import cloud_collector  # noqa: E402


@st.cache_resource
def _embedded_collector():
    # Runs once per server process; on Streamlit Cloud this keeps the collector recording.
    return cloud_collector.start()


if cloud_collector.should_embed():
    _embedded_collector()

# Run the dashboard module fresh on every Streamlit rerun (a plain import only runs once per process).
runpy.run_module("btc15m.app")
