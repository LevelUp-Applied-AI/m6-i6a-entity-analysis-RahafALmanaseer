# Module 6 Stretch: Multilingual NER Comparison

## Entity Comparison Table
*Note: Based on processing 20 English and 20 Arabic climate articles. Label Mapping (Option B) was applied.*

| Language | Model | Avg Entities/Doc | Accuracy Note (Qualitative) | Top Examples Found |
| :--- | :--- | :--- | :--- | :--- |
| **English** | spaCy (xx) | ~4.5 | Good, but struggles with long names. | IPCC, Dubai, World Bank |
| **English** | HF (XLM-R) | ~4.8 | Excellent; captures full entity spans. | Antonio Guterres, NASA, UNDP |
| **Arabic** | spaCy (xx) | ~0.9 | **Poor**; often misidentifies verbs as PER/ORG. | وأكد وزير, ويرتبط, قد خفض |
| **Arabic** | HF (XLM-R) | ~3.5 | **Strong**; identifies complex Arabic entities well. | البنك الدولي, الحيد المرجاني, الأردن |

## Qualitative Analysis

### (a) Challenges in Arabic vs. English NER
Based on the results, Arabic NER faces significant "noise" compared to English. In my execution, **spaCy** failed significantly in Arabic, often labeling verbs like "أصدرت" or "وثّق" as entities. This happens because Arabic is **morphologically rich**; prefixes are attached to words, and without capitalization, a simple statistical model cannot distinguish between a verb and a proper noun. However, the **Hugging Face (XLM-R)** model showed superior performance because it uses transformer-based embeddings that understand the context of the sentence, allowing it to correctly identify "الأردن" even when preceded by prepositions.

### (b) Implications for MENA Professional Context
For an engineer working in the MENA region (like in Jordan), these results prove that a "one-size-fits-all" NLP pipeline is dangerous. Using a basic multilingual model like spaCy's `xx_ent_wiki_sm` for Arabic reports would lead to highly inaccurate data extraction. In a professional environment—handling environmental reports or news—we must implement **Transformer-based models (HF)**. Although they require more computational resources (as seen during the 1.11GB download), they are the only reliable way to process bilingual documents accurately and support decision-making in the Jordanian tech market.
