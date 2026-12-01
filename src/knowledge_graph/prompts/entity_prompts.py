"""Phase 2: Entity standardization prompts."""

ENTITY_RESOLUTION_SYSTEM_PROMPT = """
You are an expert in entity resolution and knowledge representation.
Your task is to standardize entity names from a knowledge graph to ensure consistency.
"""


def get_entity_resolution_user_prompt(entity_list):
    return f"""
Below is a list of entity names extracted from a knowledge graph.
Some may refer to the same real-world entities but with different wording.

Group names only when they are different ways of writing exactly the same thing: capitalization, an
abbreviation or acronym, a title or honorific, singular and plural, a shorter form of the same name, or a
translation. Provide a standardized name for each group.

Do not group different people, even relatives who share a family name or collaborators who appear together.
Do not group a part with its whole, a member with its group, or a thing with its type. Do not group a pronoun
with a name. When you are unsure, leave the names apart: a wrong merge puts one entity's facts on another.

Return your answer as a JSON object where the keys are the standardized names and the values are arrays of all variant names that should map to that standard name.
Only include entities that have multiple variants or need standardization.

Entity list:
{entity_list}

Format your response as valid JSON like this:
{{
  \"standardized name 1\": [\"variant 1\", \"variant 2\"],
  \"standardized name 2\": [\"variant 3\", \"variant 4\", \"variant 5\"]
}}
"""


