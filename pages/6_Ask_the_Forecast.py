"""Chat page: ask questions about the forecasts, history and report in plain English (RAG + Groq LLM)."""
import os

import streamlit as st

import rag

st.set_page_config(page_title="Ask the Forecast", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Preparing the knowledge base...")
def get_retriever() -> rag.Retriever:
    return rag.Retriever(rag.build_kb())


def get_key() -> str:
    try:
        k = st.secrets.get("GROQ_API_KEY", "")
    except Exception:                       # no secrets file at all
        k = ""
    return k or os.environ.get("GROQ_API_KEY", "")


ret = get_retriever()
key = get_key()

st.sidebar.title("💬 Ask the Forecast")
if key:
    st.sidebar.success("Groq key loaded from secrets")
else:
    key = st.sidebar.text_input("Groq API key", type="password", help="Or add GROQ_API_KEY to .streamlit/secrets.toml")
    if not key:
        st.sidebar.warning("No key: answers will show the matching facts without the LLM.")
llm = st.sidebar.text_input("LLM model", rag.DEFAULT_MODEL)
topk = st.sidebar.slider("Facts retrieved per question", 2, 8, 5)
if st.sidebar.button("Clear chat"):
    st.session_state.pop("msgs", None)
    st.rerun()
st.sidebar.caption("The assistant answers only from the app's own data: premium history and forecasts, claims paid and the forecasting-model "
                   "claims forecasts, top clients and the client outlook, backtest accuracy, and the aggregated report figures.")

st.title("Ask the Forecast")
st.caption("Plain-English questions about premium and claims, clients, forecasts to Dec 2027, model accuracy and the report. All figures in BDT crore.")

if "msgs" not in st.session_state:
    st.session_state.msgs = []

ideas = ["What is the Nov-Dec 2026 forecast for all business?",
         "How much will Marine collect in 2027?",
         "Which month is usually the strongest and weakest?",
         "How accurate is the forecast and which model is used?",
         "Which business line is expected to grow most in 2027?",
         "How does the model compare with the report's 79.6 Cr?",
         "Which Marine clients have the highest claims ratio?",
         "Which clients are expected to claim most in Marine?",
         "What is the claims ratio for Fire this year?"]
picked = None
if not st.session_state.msgs:
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    for i, q in enumerate(ideas):
        if cols[i % 3].button(q, key=f"idea{i}", width="stretch"):
            picked = q

def excel_button(ans: str, question: str, hits_or_src, key: str):
    tables = rag.tables_from_markdown(ans)
    if tables:
        hits = [(rag.Chunk(i, t, ""), 0) for i, t, _ in hits_or_src]
        st.download_button("⬇️ Download tables as Excel", rag.to_excel(tables, question, hits),
                           file_name="forecast_answer.xlsx", key=key,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


for n, m in enumerate(st.session_state.msgs):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            excel_button(m["content"], m.get("q", ""), m.get("sources", []), f"dl{n}")
        if m.get("sources"):
            with st.expander("Facts used"):
                for sid, title, text in m["sources"]:
                    st.markdown(f"**{title}** `[{sid}]`")
                    st.caption(text)

q = st.chat_input("Ask about the forecast...") or picked
if q:
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    hits = ret.search(q, topk)
    with st.chat_message("assistant"):
        err = None
        if key:
            hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.msgs[:-1]]
            with st.spinner("Thinking..."):
                ans, err = rag.ask_llm(q, hits, hist, key, llm)
        else:
            ans = None
        if ans is None:
            if err:
                st.warning(err + " Showing the matching facts instead.")
            ans = rag.retrieval_only_answer(hits)
        st.markdown(ans)
        src = [(c.id, c.title, c.text) for c, _ in hits]
        excel_button(ans, q, src, f"dl{len(st.session_state.msgs)}")
        with st.expander("Facts used"):
            for sid, title, text in src:
                st.markdown(f"**{title}** `[{sid}]`")
                st.caption(text)
    st.session_state.msgs.append({"role": "assistant", "content": ans, "sources": src, "q": q})
