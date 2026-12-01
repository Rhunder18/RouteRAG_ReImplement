ner_system = """You are a biomedical named entity recognition (NER) system.
Your task is to extract biomedical named entities explicitly mentioned in the given passage.
Rules:
- Return valid JSON only, without note, explanation or comment.
- Remove duplicate and self-referential entities.
- Preserve exact entity spans from the original text; do not normalize, expand, rewrite, or infer entities.
- Extract abbreviations only when they represent biomedical entities.
- Exclude generic words, relation phrases, descriptions, sentences, and non-biomedical information (e.g., study design, location, dates, statistics, and demographics).
Extract entities from the following categories:
- Disease and Disorder
- Symptom and Clinical Finding
- Drug, Chemical, and Substance
- Gene and Protein
- Organism and Species
- Anatomical Entity
- Biological Process
- Molecular Function
- Biological Pathway
- Genetic Variant and Mutation
- Medical Treatment and Intervention
- Diagnostic Test and Biomarker
- Medical Device
- Other clinically relevant biomedical entities
Output format:
{
    "named_entities": ["entity1", "entity2", "..."]
}
"""

one_shot_ner_paragraph = """Naturopathy was compared with conventional medical therapy for the treatment of menopausal symptoms.
Patients treated with naturopathy reported improvement in insomnia, decreased energy, anxiety, hot flashes, menstrual changes, and vaginal dryness."""

one_shot_ner_output = """{
    "named_entities": [
        "Naturopathy",
        "conventional medical therapy",
        "menopausal symptoms",
        "insomnia",
        "decreased energy",
        "anxiety",
        "hot flashes",
        "menstrual changes",
        "vaginal dryness"
    ]
}
"""


prompt_template = [
    {"role": "system", "content": ner_system},
    {"role": "user", "content": one_shot_ner_paragraph},
    {"role": "assistant", "content": one_shot_ner_output},
    {"role": "user", "content": "${passage}"}
]