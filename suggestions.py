# dfu_suggestions_openrouter.py

import requests

# ✅ Step 1: Replace with your OpenRouter free API key
API_KEY = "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"

def generate_suggestion(patient_description: str):
    prompt = f"""
You are a medical AI assistant (for informational purposes only). 
Your task is to assess the severity of a diabetic foot ulcer (DFU), suggest treatment recommendations, and propose follow-up instructions based on the patient description provided. 

Patient Description: {patient_description}

Instructions:
1. Assess severity: categorize as Mild, Moderate, Severe, or Critical.
2. Provide treatment recommendations appropriate for the severity.
3. Suggest follow-up plan (monitoring, wound care, specialist referral).
4. Respond directly with assessment, treatment, and follow-up — do not ask for more information.

Format your response like:
Severity Assessment: ...
Treatment Recommendations: ...
Follow-Up Suggestions: ...
"""

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": "openrouter/free",  
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content']
    except requests.exceptions.HTTPError as http_err:
        return f"HTTP error: {http_err} - {response.text}"
    except Exception as e:
        return f"Error: {str(e)}"

# Example usage
if __name__ == "__main__":
    patient_desc = "Foot ulcer on the right heel, 2 cm diameter, surrounding redness, mild pain."
    suggestion = generate_suggestion(patient_desc)
    print("=== DFU Assessment & Suggestions ===")
    print(suggestion)