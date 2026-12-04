"""AI Video Summarizer web app: entry point and navigation.

Run from the project folder, with the venv active:
    streamlit run app/streamlit_app.py

Three pages, in a menu at the top:
    About               views/about.py      who made this and how the pipeline works
    Summarize a Video   views/summarize.py  upload a video and get a summary (needs the GPU and Ollama)
    Results             views/results.py    the evaluation results (reads saved results only)
Shared code (author details, colors, loaders, chart helpers) is in common.py.
"""

import streamlit as st

st.set_page_config(page_title="AI Video Summarizer", page_icon=":material/summarize:", layout="wide")

page = st.navigation(
    [
        st.Page("views/about.py", title="About", icon=":material/person:", default=True),
        st.Page("views/summarize.py", title="Summarize a Video", icon=":material/movie:"),
        st.Page("views/results.py", title="Results", icon=":material/bar_chart:"),
    ],
    position="top",
)
page.run()
