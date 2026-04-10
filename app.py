# Setup:
# pip install streamlit groq google-generativeai python-dotenv
#
# .env example:
# GROQ_API_KEY=your_groq_key
# GOOGLE_API_KEY=your_google_key
#
# Run:
# streamlit run app.py

import os
import time

import google.generativeai as genai
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_MODEL = "llama-3.1-8b-instant"
GEMINI_MODEL = "gemini-2.5-flash-lite"

GROQ_RATE_PER_1K = 0.0002
GEMINI_RATE_PER_1K = 0.002


def estimate_tokens(text):
    """Approximate token count with a simple chars/4 rule."""
    return int(max(1, len(text) / 4)) if text else 0


def calculate_cost(tokens, rate):
    """Estimate cost from token count and per-1k rate."""
    return (tokens / 1000) * rate


def run_groq(prompt):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Add it to your .env file.")

    client = Groq(api_key=api_key)
    start = time.time()
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        max_tokens=300,
    )
    latency = time.time() - start

    response_text = chat_completion.choices[0].message.content or ""
    return response_text.strip(), latency


def run_gemini(prompt):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY. Add it to your .env file.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(GEMINI_MODEL)

    start = time.time()
    response = model.generate_content(
        prompt,
        generation_config={"max_output_tokens": 300},
    )
    latency = time.time() - start

    response_text = (response.text or "").strip() if response else ""
    return response_text, latency


st.set_page_config(page_title="SLM vs LLM Cost Simulator", page_icon=":bar_chart:")

st.title("SLM vs LLM Cost Simulator")
st.caption("Compare token usage, latency, and cost")

prompt = st.text_area("Enter your prompt", height=180, placeholder="Type your prompt here...")
task_type = st.selectbox(
    "Task Type",
    ["Summarization", "Information Extraction", "Classification"],
)

st.markdown("### Scale Simulation")
users = st.slider("Daily Users", min_value=1, max_value=10000, value=2000)
requests_per_user = st.slider(
    "Requests per user per day", min_value=1, max_value=100, value=20
)

if st.button("Run Comparison", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt before running comparison.")
        st.stop()

    shaped_prompt = f"Task: {task_type}\n\nPrompt:\n{prompt.strip()}"

    try:
        groq_output, groq_latency = run_groq(shaped_prompt)
        gemini_output, gemini_latency = run_gemini(shaped_prompt)
    except Exception as err:
        st.error(f"Model call failed: {err}")
        st.stop()

    groq_input_tokens = estimate_tokens(shaped_prompt)
    groq_output_tokens = estimate_tokens(groq_output)
    groq_total_tokens = groq_input_tokens + groq_output_tokens
    groq_cost = calculate_cost(groq_total_tokens, GROQ_RATE_PER_1K)

    gemini_input_tokens = estimate_tokens(shaped_prompt)
    gemini_output_tokens = estimate_tokens(gemini_output)
    gemini_total_tokens = gemini_input_tokens + gemini_output_tokens
    gemini_cost = calculate_cost(gemini_total_tokens, GEMINI_RATE_PER_1K)

    st.markdown("### Comparison Results")
    comparison_df = pd.DataFrame(
        [
            {
                "Model": "Groq LLaMA 3.1",
                "Input Tokens": groq_input_tokens,
                "Output Tokens": groq_output_tokens,
                "Total Tokens": groq_total_tokens,
                "Latency (seconds)": round(groq_latency, 3),
                "Cost (USD)": round(groq_cost, 6),
            },
            {
                "Model": "Gemini",
                "Input Tokens": gemini_input_tokens,
                "Output Tokens": gemini_output_tokens,
                "Total Tokens": gemini_total_tokens,
                "Latency (seconds)": round(gemini_latency, 3),
                "Cost (USD)": round(gemini_cost, 6),
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True)

    groq_daily_cost = groq_cost * users * requests_per_user
    groq_monthly_cost = groq_daily_cost * 30

    gemini_daily_cost = gemini_cost * users * requests_per_user
    gemini_monthly_cost = gemini_daily_cost * 30

    st.markdown("### Scale Cost Results")
    scale_df = pd.DataFrame(
        [
            {
                "Model": "Groq LLaMA 3.1",
                "Cost per Request": round(groq_cost, 6),
                "Daily Cost": round(groq_daily_cost, 2),
                "Monthly Cost": round(groq_monthly_cost, 2),
            },
            {
                "Model": "Gemini",
                "Cost per Request": round(gemini_cost, 6),
                "Daily Cost": round(gemini_daily_cost, 2),
                "Monthly Cost": round(gemini_monthly_cost, 2),
            },
        ]
    )
    st.dataframe(scale_df, use_container_width=True)

    savings = ((gemini_cost - groq_cost) / gemini_cost) * 100 if gemini_cost else 0.0
    st.metric("Cost Savings (%)", f"{savings:.2f}%")
    token_usage_diff_pct = (
        abs(gemini_total_tokens - groq_total_tokens) / gemini_total_tokens * 100
        if gemini_total_tokens
        else 0.0
    )
    cost_diff_pct = (
        ((gemini_cost - groq_cost) / groq_cost) * 100 if groq_cost else 0.0
    )
    cost_multiple = (gemini_cost / groq_cost) if groq_cost else 0.0
    st.info(
        f"For similar token usage ({groq_total_tokens} vs {gemini_total_tokens}), "
        f"Groq is {cost_multiple:.1f}x cheaper than Gemini.\n"
        "At scale, this leads to exponential cost savings."
    )
    st.markdown(
        f"**Token usage difference:** ~{token_usage_diff_pct:.1f}%  \n"
        f"**Cost difference:** ~{cost_diff_pct:.0f}%"
    )

    st.markdown("### Cost per Request Visualization")
    chart_df = pd.DataFrame(
        {
            "Model": ["Groq LLaMA 3.1", "Gemini"],
            "Cost per request (USD)": [groq_cost, gemini_cost],
        }
    ).set_index("Model")
    st.bar_chart(chart_df)
