import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pickle
import torch.nn.functional as F
import numpy as np

# ---------- Load Model & Tokenizer ----------
tokenizer = BertTokenizer.from_pretrained("symptom_disease_bert")
model = BertForSequenceClassification.from_pretrained("symptom_disease_bert")
model.eval()

# ---------- Load Label Encoder ----------
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# ---------- Define Basic Recommendations ----------
recommendations = {
    "flu": "Rest, stay hydrated, consult a doctor if symptoms persist.",
    "pneumonia": "Consult a doctor immediately and consider chest X-ray.",
    "malaria": "Seek medical attention for proper testing and treatment.",
    "cold": "Rest, drink warm fluids, and monitor symptoms.",
    "covid": "Self-isolate, monitor symptoms, and get tested if needed.",
    "bronchitis": "Rest, use a humidifier, and consult a doctor if fever or thick, colored mucus develops.",
    "migraine": "Rest in a dark, quiet room, apply a cold pack, and use over-the-counter pain relievers or prescription medication as directed.",
    "strep throat": "See a doctor for a swab test and antibiotics; do not share eating utensils or drinks.",
    "urinary tract infection (UTI)": "Consult a doctor for a urine test and antibiotics; drink plenty of water and avoid irritating drinks (e.g., caffeine).",
    "sprain/strain": "Apply R.I.C.E. (Rest, Ice, Compression, Elevation) and use over-the-counter pain relievers; seek medical attention if pain is severe or mobility is significantly limited.",
    "common cold": "Rest, drink plenty of fluids, and use over-the-counter decongestants or pain relievers (like acetaminophen or ibuprofen) for symptoms.",
    "influenza (flu)": "Rest in bed, stay hydrated, and use over-the-counter medicine for fever and aches; contact a doctor about antiviral options, especially if you are high-risk.",
    "sore throat": "Gargle with warm salt water, drink warm liquids (like tea with honey), and use lozenges or throat sprays for temporary relief.",
    "diarrhea": "Drink clear fluids and electrolyte solutions (e.g., oral rehydration salts) to prevent dehydration; eat bland foods (BRAT diet: Bananas, Rice, Applesauce, Toast).",
    "constipation": "Increase fiber intake (fruits, vegetables, whole grains), drink plenty of water, and try a mild over-the-counter laxative if necessary.",
    "heartburn/indigestion": "Avoid spicy, fatty, or acidic foods, eat smaller meals, do not lie down immediately after eating, and use over-the-counter antacids.",
    "minor cuts and scrapes": "Clean the wound gently with soap and water, apply an antiseptic ointment, and cover it with a clean, sterile bandage.",
    "minor burn (first degree)": "Hold the burned area under cool running water for 10-15 minutes or apply a cool, wet compress; do not use ice, butter, or oil.",
    "tension headache": "Rest, apply a heat or ice pack to the neck and head, and take over-the-counter pain relievers (like ibuprofen or aspirin).",
    "insect bites and stings": "Wash the area with soap and water, apply a cold pack to reduce swelling, and use hydrocortisone cream or oral antihistamines for itching.",
    "conjunctivitis (pink eye)": "Stop wearing contact lenses, use a clean compress (cold or warm), and avoid touching the eyes. See a doctor if symptoms worsen or vision changes.",
    "hay fever/seasonal allergies": "Limit outdoor exposure when pollen counts are high, use nasal rinses, and take over-the-counter antihistamines or nasal corticosteroid sprays.",
    "nausea and vomiting": "Rest the stomach by avoiding food for a few hours, then sip clear liquids (e.g., water, ginger ale, clear broth); avoid milk and solid foods initially.",
    "dizziness/vertigo": "Sit or lie down immediately to prevent falls; avoid sudden head movements; consult a doctor if symptoms are severe or persistent.",
    "sunburn": "Apply cool compresses or take a cool bath; use aloe vera lotion or moisturizing cream; stay hydrated and take over-the-counter pain relievers for discomfort."
}

# ---------- Prediction Function ----------
def predict_topk(text, k=3):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=1).numpy()[0]
    topk_idx = probs.argsort()[-k:][::-1]
    topk_labels = label_encoder.inverse_transform(topk_idx)
    topk_probs = probs[topk_idx]
    return list(zip(topk_labels, topk_probs))

# ---------- Streamlit UI ----------
st.title("🩺 AI-Powered Symptom → Disease Predictor")
st.write("Enter your symptoms (comma or space separated):")
user_input = st.text_input("Symptoms:")

if st.button("Predict"):
    if user_input.strip():
        results = predict_topk(user_input)
        st.subheader("Top Predictions:")
        for disease, prob in results:
            st.write(f"**{disease}** — Confidence: {prob*100:.2f}%")
            advice = recommendations.get(disease.lower(), "Consult a doctor for guidance.")
            st.write(f"💡 Advice: {advice}")
            st.write("---")
    else:
        st.warning("Please enter symptoms!")
