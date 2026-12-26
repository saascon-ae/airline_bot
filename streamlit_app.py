import os
import openpyxl
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Key: Streamlit Cloud secrets first, then .env / environment.
secrets_error = None
try:
    api_key = st.secrets["OPENAI_API_KEY"]
except Exception as e:
    secrets_error = f"{type(e).__name__}: {e}"
    api_key = os.getenv("OPENAI_API_KEY")


@st.cache_resource
def load_system_prompt():
    ws = openpyxl.load_workbook(os.path.join(BASE, "Airline_QA_Dataset_for_LLM_Training.xlsx"))["QA Dataset"]
    rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r[2]]
    kb = "\n\n".join(f"[{i}] Category: {c}\nQ: {q}\nA: {a}" for i, c, q, a in rows)
    return f"""You are the customer support assistant for SkyNova Airways.
Answer ONLY using the knowledge base below. Paraphrase naturally, be concise and friendly,
and combine entries when a question spans several. If the answer is not in the knowledge base,
say you don't have that information and suggest contacting the 24/7 contact centre.
Never invent policies, fees or numbers. Politely decline unrelated topics.

KNOWLEDGE BASE:
{kb}""", len(rows)


system_prompt, n = load_system_prompt()
st.set_page_config(page_title="SkyNova Airways Assistant", page_icon="✈")
st.title("✈ SkyNova Airways Assistant")
st.caption(f"Answers based on {n} support Q&As")

if not api_key:
    st.error("OPENAI_API_KEY is not set. Add it to Streamlit secrets or .env.")
    if secrets_error:
        st.info(f"Reading secrets failed ({secrets_error}). Secrets must be TOML: "
                'OPENAI_API_KEY = "sk-..." (with spaces and double quotes).')
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant",
        "content": "Hello! Ask me about bookings, baggage, check-in, refunds and more."}]
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if prompt := st.chat_input("Type your question…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    history = st.session_state.messages[-12:]
    r = OpenAI(api_key=api_key).chat.completions.create(
        model=MODEL, temperature=0.2,
        messages=[{"role": "system", "content": system_prompt}] + history)
    reply = r.choices[0].message.content
    st.chat_message("assistant").write(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
