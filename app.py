import streamlit as st
import requests
import pandas as pd
import google.generativeai as genai
import json
import time

# --- UI CONFIGURATION ---
st.set_page_config(page_title="Startup Evaluator Tool", layout="wide")
st.title("🚀 Startup Evaluator Tool")
st.markdown("Enter a list of company domains to fetch financials, founder profiles, and employee data using Apollo.io and Gemini.")

# --- SIDEBAR FOR API KEYS ---
with st.sidebar:
    st.header("🔑 API Credentials")
    apollo_api_key = st.text_input("Apollo.io API Key", type="password")
    gemini_api_key = st.text_input("Gemini API Key", type="password")
    st.markdown("*(Keep these keys secure. For a permanent internal deployment, move these to Streamlit Secrets).*")

# --- CORE FUNCTIONS ---
def get_apollo_data(domain, api_key):
    """Fetches organization data from Apollo.io."""
    url = "https://api.apollo.io/v1/organizations/enrich"
    headers = {
        "Cache-Control": "no-cache",
        "Content-Type": "application/json"
    }
    data = {
        "api_key": api_key,
        "domain": domain
    }
    
    response = requests.post(url, headers=headers, json=data)
    if response.status_code == 200:
        return response.json().get("organization", {})
    else:
        return {"error": f"Apollo API Error: {response.status_code}"}

def synthesize_with_gemini(domain, apollo_data, api_key):
    """Uses Gemini to fill in gaps and format the data into a strict JSON structure."""
    genai.configure(api_key=api_key)
    # Using the standard model for general text/data tasks
    model = genai.GenerativeModel('gemini-1.5-flash') 
    
    prompt = f"""
    You are an expert venture capital analyst evaluating Indian startups.
    I am providing you with raw data pulled from Apollo.io for the domain: {domain}.
    
    Raw Apollo Data:
    {json.dumps(apollo_data, indent=2)}
    
    Based on this data AND your own broad knowledge base about Indian startups, extract and fill in the following details. If exact numbers aren't available, provide the best known estimate or state "Not Publicly Disclosed".
    
    Respond ONLY with a valid JSON object matching this exact structure, nothing else:
    {{
        "Company Name": "",
        "Website": "",
        "Head Location": "",
        "Employee Size": "",
        "Employee Growth/Degrowth": "Summarize recent hiring trends or state unknown",
        "Revenue & Financials": "Summarize revenue, funding rounds, or valuation",
        "Founder Profile": "Names and brief background of the founders"
    }}
    """
    
    try:
        response = model.generate_content(prompt)
        # Clean the response to ensure it parses as JSON (removes markdown formatting if present)
        clean_json = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_json)
    except Exception as e:
        return {
            "Company Name": domain, 
            "Error": f"Gemini parsing failed: {str(e)}"
        }

# --- MAIN APP UI ---
input_domains = st.text_area("Enter Company Domains (one per line)", placeholder="zomato.com\nzerodha.com\ncred.club")

if st.button("Evaluate Startups"):
    if not apollo_api_key or not gemini_api_key:
        st.warning("⚠️ Please enter both Apollo and Gemini API keys in the sidebar.")
    elif not input_domains.strip():
        st.warning("⚠️ Please enter at least one domain.")
    else:
        domains = [d.strip() for d in input_domains.split('\n') if d.strip()]
        results = []
        
        # Progress bar
        progress_text = "Evaluating companies. Please wait..."
        my_bar = st.progress(0, text=progress_text)
        
        for i, domain in enumerate(domains):
            # Update status
            st.toast(f"Processing {domain}...")
            
            # Step 1: Fetch Apollo Data
            apollo_raw = get_apollo_data(domain, apollo_api_key)
            
            # Step 2: Synthesize with Gemini
            final_data = synthesize_with_gemini(domain, apollo_raw, gemini_api_key)
            results.append(final_data)
            
            # Update progress
            my_bar.progress((i + 1) / len(domains), text=f"Processed {domain}")
            
            # Rate limiting sleep (Optional but recommended for free tier APIs)
            time.sleep(1) 
            
        my_bar.empty()
        
        # Display Results
        st.success("✅ Evaluation Complete!")
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)
        
        # Allow CSV Download
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name='startup_evaluation.csv',
            mime='text/csv',
        )