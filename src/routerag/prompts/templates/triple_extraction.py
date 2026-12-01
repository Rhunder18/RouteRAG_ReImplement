from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

ner_conditioned_re_system = """You are an expert biomedical relation extraction system.
Extract biomedical relations explicitly stated or directly supported by the given passage and represent them as RDF-style triples.
Rules:
- Return unique factual triples only. Remove duplicate and self-referential entities.
- Return valid JSON only, without note, explanation or comment.
- If no valid relations are found, return an empty list.
- Use the provided named entity list as the primary entity source. Each triple must contain at least one listed entity; preferably, both subject and object should be listed entities.
- Extract only explicitly stated or directly supported relations. Do not introduce external knowledge or unsupported assumptions.
- Do not infer causality from correlations, associations, statistical findings, or experimental observations.
- Distinguish treatment, prevention, causation, association, experimental effects, biological mechanisms, and diagnostic relationships.
- Preserve relation direction and meaning. Resolve pronouns and abbreviations only when references are unambiguous.
- Treat uncertainty terms (e.g., "may", "might", "suggests", "potentially") cautiously; never convert them into definitive claims.
- Use concise, consistent relation labels in snake_case (e.g., treats, prevents, associated_with, causes, inhibits, activates, regulates, expressed_in, located_in, has_symptom, diagnosed_by, targets, interacts_with, affects, predicts).

Output format:
{
    "triples": [
        ["subject", "relation", "object"]
    ]
}
"""


ner_conditioned_re_frame = """Extract biomedical relations from the passage using the provided named entity list.
Paragraph:
```
{passage}
```
    
Named Entity List:
{named_entity_json}

Return a JSON object containing the extracted triples.
"""


ner_conditioned_re_input = ner_conditioned_re_frame.format(passage=one_shot_ner_paragraph, named_entity_json=one_shot_ner_output)


ner_conditioned_re_output = """{
    "triples": [
        ["Naturopathy", "compared with", "conventional medical therapy"],
        ["Naturopathy", "evaluated for treatment of", "menopausal symptoms"],
        ["Naturopathy", "associated with reported improvement in", "insomnia"],
        ["Naturopathy", "associated with reported improvement in", "decreased energy"],
        ["Naturopathy", "associated with reported improvement in", "anxiety"],
        ["Naturopathy", "associated with reported improvement in", "hot flashes"],
        ["Naturopathy", "associated with reported improvement in", "menstrual changes"],
        ["Naturopathy", "associated with reported improvement in", "vaginal dryness"]
    ]
}
"""


prompt_template = [
    {"role": "system", "content": ner_conditioned_re_system},
    {"role": "user", "content": ner_conditioned_re_input},
    {"role": "assistant", "content": ner_conditioned_re_output},
    {"role": "user", "content": convert_format_to_template(original_string=ner_conditioned_re_frame, placeholder_mapping=None, static_values=None)}
]