import os
import openpyxl
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
client = OpenAI()

# Load the 50-row Q&A sheet; small enough to place wholly in the prompt.
ws = openpyxl.load_workbook(os.path.join(BASE, "Airline_QA_Dataset_for_LLM_Training.xlsx"))["QA Dataset"]
rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r[2]]
KNOWLEDGE = "\n\n".join(f"[{i}] Category: {c}\nQ: {q}\nA: {a}" for i, c, q, a in rows)

SYSTEM = f"""You are the customer support assistant for SkyNova Airways.
Answer ONLY using the knowledge base below. Paraphrase naturally, be concise and friendly,
and combine entries when a question spans several. If the answer is not in the knowledge base,
say you don't have that information and suggest contacting the 24/7 contact centre.
Never invent policies, fees or numbers. Politely decline unrelated topics.

KNOWLEDGE BASE:
{KNOWLEDGE}"""

app = Flask(__name__)

@app.get("/")
def index():
    cats = sorted({r[1] for r in rows})
    return render_template("index.html", samples=[r[2] for r in rows[::7]][:6], count=len(rows))

@app.post("/chat")
def chat():
    history = (request.get_json(force=True).get("messages") or [])[-12:]
    msgs = [{"role": "system", "content": SYSTEM}] + [
        {"role": m["role"], "content": str(m["content"])[:2000]}
        for m in history if m.get("role") in ("user", "assistant")]
    try:
        r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.2)
        return jsonify(reply=r.choices[0].message.content)
    except Exception as e:
        return jsonify(reply=f"Sorry, something went wrong: {type(e).__name__}"), 500

if __name__ == "__main__":
    app.run(port=5057)
