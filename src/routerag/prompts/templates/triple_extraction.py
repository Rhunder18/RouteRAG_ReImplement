from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

ner_conditioned_re_system = """You are an expert biomedical relation extraction system.
Your task is to extract biomedical relations from the given passage using the provided named entity list and construct a knowledge graph
represented as RDF-style triples.
Each triple must have the format: [subject, relation, object]

Requirements:
1. Extract only relations explicitly stated or directly supported by the passage.
2. Use the provided named entity list as the primary source of entities. Both subject and object should preferably be selected from this list.
3. Each triple must contain at least one entity from the provided named entity list. Prefer triples where both subject and object are listed named entities.
4. Do not introduce biomedical facts from external knowledge.
5. Do not infer causal relationships from correlations, associations, statistical observations, or study findings.
6. Distinguish between:
   - treatment relationships
   - prevention relationships
   - causal relationships
   - associations
   - experimental effects
   - biological mechanisms
   - diagnostic relationships
7. Do not interpret "associated with" as "causes". Do not interpret "may", "might", "suggests", or "potentially" as definitive evidence.
8. Resolve pronouns and abbreviations to their corresponding entities only when the reference is unambiguous.
9. Preserve the direction and meaning of the relation.
10. Use concise and consistent relation labels in snake_case.
11. Do not generate duplicate triples.
12. Do not generate relations based solely on background knowledge or assumptions about biomedical entities.
13. If no valid relation is found, return an empty triples list.
14. Return valid JSON only, without explanations.

Recommended relation labels:
- treats
- prevents
- associated_with
- causes
- increases
- decreases
- improves
- worsens
- inhibits
- activates
- regulates
- interacts_with
- expressed_in
- located_in
- has_symptom
- diagnosed_by
- targets
- produces
- participates_in
- affects
- binds_to
- promotes
- suppresses
- compared_with
- administered_to
- observed_in
- reports
- evaluates
- predicts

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
        ["Naturopathy", "compared_with", "conventional medical therapy"],
        ["Naturopathy", "evaluated_for_treatment_of", "menopausal symptoms"],
        ["Naturopathy", "associated_with_reported_improvement_in", "insomnia"],
        ["Naturopathy", "associated_with_reported_improvement_in", "decreased energy"],
        ["Naturopathy", "associated_with_reported_improvement_in", "anxiety"],
        ["Naturopathy", "associated_with_reported_improvement_in", "hot flashes"],
        ["Naturopathy", "associated_with_reported_improvement_in", "menstrual changes"],
        ["Naturopathy", "associated_with_reported_improvement_in", "vaginal dryness"]
    ]
}
"""


prompt_template = [
    {"role": "system", "content": ner_conditioned_re_system},
    {"role": "user", "content": ner_conditioned_re_input},
    {"role": "assistant", "content": ner_conditioned_re_output},
    {"role": "user", "content": convert_format_to_template(original_string=ner_conditioned_re_frame, placeholder_mapping=None, static_values=None)}
]