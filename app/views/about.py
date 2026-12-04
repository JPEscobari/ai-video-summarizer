"""About page: who made this, what the project is, and how a video becomes a summary."""

import streamlit as st

from common import GLOSSARY, PIPELINE_DOT, author_header

author_header()
st.divider()
st.title("AI Video Summarizer: Comparing Llama 3 8B to Mistral 7B")
st.markdown(
    "This project compares two open-weight language models, **Llama 3 8B** (by Meta) and **Mistral 7B** (by Mistral AI). \n\n"
    "Anyone can download these models and run them on their own computer, with no cloud service or subscription. "
    "In this case, I ran both on a gaming laptop (NVIDIA RTX 4050, 6 GB of GPU memory)"
)
st.subheader("How a video becomes a summary")
st.graphviz_chart(PIPELINE_DOT)
st.markdown(
    """
1. **Extract the audio** from the video.
2. **Transcribe it** into text with Whisper (a model that recognizes speech).
3. **Cut the transcript into chunks** of about 1,000 words, because a transcript is often too long for the model
   to read at once.
4. **Summarize each chunk** (*map*).
5. **Combine the partial summaries** into one final summary (*reduce*).
.
"""
)
with st.expander("Important technical terms used on this page"):
    st.markdown(GLOSSARY)

st.divider()
st.markdown("**Explore the project**")
a, b = st.columns(2)
a.page_link("views/summarize.py", label="Summarize a Video", icon=":material/movie:")
b.page_link("views/results.py", label="Results", icon=":material/bar_chart:")
