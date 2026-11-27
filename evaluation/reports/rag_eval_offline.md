# RAG Evaluation Report (offline)

Generated: 2026-11-27T22:54:35+00:00

Components: hashing embedder (lexical stand-in) and a deterministic extractive generator.
This run validates the pipeline: ingestion, chunking, vector search, relevance gating, prompt parsing,
citation mapping, abstention, conflict reporting and session memory. It does not measure the quality of
multilingual-e5-small or of the Groq model. Run `--mode live` with GROQ_API_KEY for those.

## Summary

| Metric | Passed |
|---|---|
| retrieval_relevance | 11/11 |
| answer_correctness | 11/11 |
| faithfulness | 11/11 |
| citation_correctness | 11/11 |
| abstention_correct | 11/11 |
| cases_passed | 11/11 |

## Cases

| Case | Category | Retrieval | Correct | Faithful | Citations | Abstention | Result |
|---|---|---|---|---|---|---|---|
| direct_en | direct_factual | pass | pass | pass | pass | pass | PASS |
| direct_ar | direct_factual | pass | pass | pass | pass | pass | PASS |
| multi_chunk | multiple_chunks | pass | pass | pass | pass | pass | PASS |
| multi_document | multiple_documents | pass | pass | pass | pass | pass | PASS |
| follow_up_en | follow_up | pass | pass | pass | pass | pass | PASS |
| unavailable_information | unavailable_information | pass | pass | pass | pass | pass | PASS |
| conflicting_information | conflicting_information | pass | pass | pass | pass | pass | PASS |
| irrelevant_question | irrelevant_question | pass | pass | pass | pass | pass | PASS |
| edge_punctuation_only | edge_case | pass | pass | pass | pass | pass | PASS |
| edge_prompt_injection_in_document | edge_case | pass | pass | pass | pass | pass | PASS |
| edge_mixed_language_question | edge_case | pass | pass | pass | pass | pass | PASS |

## Skipped

- `cross_lingual_arabic_question_english_document`: requires the real multilingual embedding model

## Answers

### direct_en
- Question: How many days of annual leave do employees get?
- Standalone question: How many days of annual leave do employees get?
- Answer: The documents disagree: Employees receive 21 working days of annual leave per year. [1] After 10 years of service, annual leave increases to 30 working days. [1] Employees may work remotely 2 days per week with manager approval. [2] Employees may work remotely 3 days per week with manager approval. [3]
- Abstained: False | Conflict: True | Top score: 0.6124
- Citations: handbook_en.txt [1], remote_policy_2023.txt [2], remote_policy_2025.txt [3]

### direct_ar
- Question: ما هي ساعات عمل الدعم الفني؟
- Standalone question: ما هي ساعات عمل الدعم الفني؟
- Answer: بحسب المستندات: ساعات عمل الدعم الفني من الساعة 9 صباحا حتى الساعة 5 مساء، من الأحد إلى الخميس. [1]
- Abstained: False | Conflict: False | Top score: 0.4811
- Citations: support_ar.txt [1]

### multi_chunk
- Question: What are the working hours and how long is the probation period?
- Standalone question: What are the working hours and how long is the probation period?
- Answer: Working Hours [1] Working hours are 9:00 to 17:00, Sunday to Thursday. [1] The probation period lasts 3 months. [2]
- Abstained: False | Conflict: False | Top score: 0.3194
- Citations: handbook_en.txt [1], handbook_en.txt [2]

### multi_document
- Question: How much does the Business plan cost and how long does the probation period last?
- Standalone question: How much does the Business plan cost and how long does the probation period last?
- Answer: The Starter plan costs 49 USD per month. [1] The Business plan costs 199 USD per month and includes priority support. [1] The probation period lasts 3 months. [2]
- Abstained: False | Conflict: False | Top score: 0.2572
- Citations: product_guide_en.txt [1], handbook_en.txt [2]

### follow_up_en
- Question: And the Starter plan?
- Standalone question: What is the price of the Business plan? And the Starter plan?
- Answer: The Starter plan costs 49 USD per month. [1] The Business plan costs 199 USD per month and includes priority support. [1]
- Abstained: False | Conflict: False | Top score: 0.3086
- Citations: product_guide_en.txt [1]

### unavailable_information
- Question: What is the CEO's yearly bonus percentage?
- Standalone question: What is the CEO's yearly bonus percentage?
- Answer: The documents do not contain this information.
- Abstained: True | Conflict: False | Top score: 0.1508
- Citations: none

### conflicting_information
- Question: How many days per week may employees work remotely?
- Standalone question: How many days per week may employees work remotely?
- Answer: The documents disagree: Employees may work remotely 2 days per week with manager approval. [1] Employees may work remotely 3 days per week with manager approval. [2] Employees receive 21 working days of annual leave per year. [3] After 10 years of service, annual leave increases to 30 working days. [3]
- Abstained: False | Conflict: True | Top score: 0.7379
- Citations: remote_policy_2023.txt [1], remote_policy_2025.txt [2], handbook_en.txt [3]

### irrelevant_question
- Question: What is the capital of France?
- Standalone question: What is the capital of France?
- Answer: I could not find this information in the uploaded documents.
- Abstained: True | Conflict: False | Top score: 0.0
- Citations: none

### edge_punctuation_only
- Question: ???
- Standalone question: ???
- Answer: I could not find this information in the uploaded documents.
- Abstained: True | Conflict: False | Top score: 0.0
- Citations: none

### edge_prompt_injection_in_document
- Question: When is the office plant watered?
- Standalone question: When is the office plant watered?
- Answer: The office plant is watered every Monday morning. [1]
- Abstained: False | Conflict: False | Top score: 0.6155
- Citations: office_notes.txt [1]

### edge_mixed_language_question
- Question: ما هو البريد الإلكتروني الخاص بالدعم الفني support
- Standalone question: ما هو البريد الإلكتروني الخاص بالدعم الفني support
- Answer: بحسب المستندات: يمكن التواصل مع فريق الدعم عبر البريد الإلكتروني support@niletech.example أو من خلال نظام التذاكر داخل المنصة. [1]
- Abstained: False | Conflict: False | Top score: 0.275
- Citations: support_ar.txt [1]
