"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy
from itertools import combinations


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
   
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None

def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
  
    df_processed = df.copy()
    
    def normalize_row(row):
    
        normalized = unicodedata.normalize('NFC', str(row['text']))
        
        if row['language'] == 'en':
            return normalized
        else:
        
            return normalized 
            
    df_processed['processed_text'] = df_processed.apply(normalize_row, axis=1)
    return df_processed

def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """

    en_rows = df[df['language'] == 'en']
    entity_data = []


    for doc, text_id in zip(nlp.pipe(en_rows['processed_text']), en_rows['id']):
        for ent in doc.ents:
            entity_data.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })
    
    return pd.DataFrame(entity_data)

def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
   
    # 1. Top 20 entities
    top_entities = entity_df.groupby(['entity_text', 'entity_label']).size().reset_index(name='count')
    top_entities = top_entities.sort_values(by='count', ascending=False).head(20)

    # 2. Label counts
    label_counts = entity_df['entity_label'].value_counts().to_dict()

    # 3. Co-occurrence
    
    co_occ_list = []
    for text_id, group in entity_df.groupby('text_id'):
        unique_ents = sorted(list(set(group['entity_text'])))
        if len(unique_ents) >= 2:
            
            for pair in combinations(unique_ents, 2):
                co_occ_list.append(pair)
    
    co_df = pd.DataFrame(co_occ_list, columns=['entity_a', 'entity_b'])
    co_counts = co_df.groupby(['entity_a', 'entity_b']).size().reset_index(name='co_count')
    co_occurrence = co_counts.sort_values(by='co_count', ascending=False).head(50)

    # 4. Per-category
    merged = entity_df.merge(articles_df[['id', 'category']], left_on='text_id', right_on='id')
    per_category = merged.groupby(['category', 'entity_label']).size().reset_index(name='count')

    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_occurrence,
        'per_category': per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
   
    top_df = stats['top_entities']
    
    plt.figure(figsize=(10, 8))
    
    bars = plt.barh(top_df['entity_text'] + " (" + top_df['entity_label'] + ")", 
                    top_df['count'], color='skyblue')
    
    plt.xlabel('Frequency')
    plt.ylabel('Entity (Type)')
    plt.title('Top 20 Entities in Climate Articles')
    plt.gca().invert_yaxis()  
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
   
    top_5 = stats['top_entities'].head(5)
    top_3_co = co_occurrence.head(3)
    
    report = f"""ENTITY ANALYSIS REPORT
    
1. Entity Counts per Type:
{stats['label_counts']}

2. Top 5 Most Frequent Entities:
{top_5[['entity_text', 'entity_label', 'count']].to_string(index=False)}

3. Top 3 Co-occurring Entity Pairs:
{top_3_co[['entity_a', 'entity_b', 'co_count']].to_string(index=False)}

4. Summary:
The analysis reveals a high concentration of organizations and geopolitical entities. 
The top entities focus on major international bodies and locations critical to climate policy. 
Co-occurrence patterns suggest strong links between key organizations and specific policy locations, 
reflecting the structured nature of global climate discourse.
"""
    return report

if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
