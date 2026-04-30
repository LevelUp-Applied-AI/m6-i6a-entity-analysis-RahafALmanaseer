import pandas as pd
import spacy
from transformers import pipeline

# Load the models
print("Loading spaCy multilingual model...")
nlp_spacy = spacy.load("xx_ent_wiki_sm")

print("Loading Hugging Face Transformer model...")
hf_ner = pipeline(
    "ner", 
    model="Davlan/xlm-roberta-base-wikiann-ner", 
    aggregation_strategy="simple"
)

# Label Mapping 
LABEL_MAP = {
    "PER": "PERSON",
    "LOC": "GPE",
    "ORG": "ORG",
    "MISC": "MISC"
}

def clean_label(label):
    """Convert model-specific labels to our standard labels."""
    return LABEL_MAP.get(label, label)

# Load Data
df = pd.read_csv('data/climate_articles.csv')

en_samples = df[df['language'] == 'en'].head(20)['text'].tolist()
ar_samples = df[df['language'] == 'ar'].head(20)['text'].tolist()

def run_comparison(texts, lang_name):
    print(f"\n--- Processing {lang_name} Texts ---")
    
    for i, text in enumerate(texts):
        print(f"\nDocument {i+1} (First 50 chars): {text[:50]}...")
        
        # Run spaCy
        spacy_doc = nlp_spacy(text)
        spacy_ents = [(ent.text, clean_label(ent.label_)) for ent in spacy_doc.ents]
        
        # Run Hugging Face
        hf_results = hf_ner(text)
        hf_ents = [(res['word'], clean_label(res['entity_group'])) for res in hf_results]
        
        print(f"  > spaCy found: {spacy_ents[:3]} (Total: {len(spacy_ents)})")
        print(f"  > HF found: {hf_ents[:3]} (Total: {len(hf_ents)})")

# Execution
run_comparison(en_samples, "English")
run_comparison(ar_samples, "Arabic")

print("\nProcessing complete. Check logs for qualitative analysis.")
