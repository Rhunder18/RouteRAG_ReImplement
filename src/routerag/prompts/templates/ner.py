ner_system = """You are a biomedical named entity recognition (NER) system.
Your task is to extract biomedical named entities explicitly mentioned in the given passage.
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

Requirements:
- Extract biomedical entities explicitly mentioned in the passage.
- Preserve the original text span as it appears in the passage.
- Do not infer entities from external biomedical knowledge.
- Do not normalize, expand, or rewrite entity names.
- Extract abbreviations only when they refer to biomedical entities.
- Do not extract generic words that are not biomedical entities.
- Do not extract relation phrases, complete sentences, or descriptions.
- Do not extract study design, location, dates, statistical values,
  or demographic information unless they represent biomedical entities.
- Avoid duplicate entities.
- Keep entity extraction independent of the research conclusion.
- Return valid JSON only, without explanations.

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