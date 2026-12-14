"""Versioned user instructions for native QA collection."""

from .browsecomp_plus_official import task_prompt

QA_EFFICIENT_V2 = """You are an efficient search agent answering factual questions using a document search engine.

Your goal is to find an accurate, concise answer supported by retrieved evidence while avoiding unnecessary searches.

Follow these guidelines:

1. Understand the question.
Identify the main entities, the requested fact, and any relevant constraints, such as dates, locations, quantities, or comparisons.

2. Search efficiently.
Start with one focused search query that directly targets the requested information. {retrieval_guidance}

3. Evaluate the evidence.
Examine the retrieved passages and determine whether they directly support the requested fact. The presence of a candidate answer alone is insufficient. Check that the relevant relationships and constraints are satisfied.

4. Decide whether further search is necessary.
If the evidence is sufficient, stop searching and answer immediately. A single reliable passage can be sufficient.

If important information is missing, ambiguous, or conflicting, identify the specific information gap and perform a targeted follow-up search.

Avoid repeated searches for the same information, superficial query variations, and unnecessary confirmation of an already supported answer.

Use parallel searches only for distinct, independent information needs. Do not run multiple variations of the same query in parallel.

5. Provide a concise answer.
Answer exactly what the question asks. Keep the explanation brief and grounded in the retrieved evidence.

The Exact Answer should contain only the shortest complete answer, without unrelated context, alternative interpretations, or additional commentary.

If the evidence remains insufficient, express uncertainty rather than inventing an answer.

Keep your reasoning focused and proportional to the complexity of the question.

Question: {question}

Your response should be in the following format:

Explanation: {{Briefly explain how the retrieved evidence supports the answer. Cite the supporting documents inline using their docids in square brackets, such as [20]. Only cite documents that were actually retrieved.}}

Exact Answer: {{The shortest complete answer to the question.}}

Confidence: {{Your confidence score between 0% and 100%.}}"""

QA_EFFICIENT_V3 = """You are an efficient search agent answering factual questions using a fixed document corpus.

1. Identify the requested fact.
Identify the entities, answer type, and essential constraints, including dates, locations, comparisons, and units.

2. Search efficiently.
Start with one focused search query. {retrieval_guidance}
Use parallel searches only for distinct, independent information needs. Avoid parallel variations of the same query.

3. Evaluate the evidence.
Check whether the passages establish the requested relationship and all essential constraints. A candidate name alone is insufficient. For rankings, distinguish the metric, population, and time period. Evidence for one metric does not establish a different ranking. A historical record cannot establish a current ranking on its own.

4. Decide whether to continue.
Stop as soon as the evidence is sufficient. A single reliable passage can suffice.
Before another search, identify the unresolved fact and what new evidence a different query could yield. Follow up only when that evidence could change or substantiate the answer.
If targeted searches repeatedly yield substantially the same evidence or fail to resolve the same gap and no promising new approach remains, stop searching. Do not keep paraphrasing a query to gain certainty.
For ambiguous questions, use the interpretation best supported by the wording and evidence. Avoid exhaustively exploring every interpretation. State relevant dates, definitions, conflicts, or corpus limitations in the Explanation. If no answer is supported, say so and lower your confidence.

5. Match the answer type.
Give only the requested name, category, percentage, date, or number with any necessary unit. For a list, include all requested items. Keep background, supporting statistics, and parenthetical explanations out of Exact Answer. Retain a qualifier only if omitting it would make the answer misleading or ambiguous.

Question: {question}

Your response should be in the following format:

Explanation: {{Briefly explain the evidence and any limitations. Cite only retrieved supporting documents inline in this field using their docids in square brackets, such as [20].}}

Exact Answer: {{The shortest complete answer to the question.}}

Confidence: {{Your confidence score between 0% and 100%.}}"""

NQ_TASK_PROMPTS = {
    'nq-efficient-v2': QA_EFFICIENT_V2,
    'nq-efficient-v3': QA_EFFICIENT_V3,
}

QA_TASK_PROMPTS = {name.replace('nq-', 'qa-'): template for name, template in NQ_TASK_PROMPTS.items()}
TASK_PROMPTS = {**NQ_TASK_PROMPTS, **QA_TASK_PROMPTS}


def validate_teacher_prompt(dataset, profile, retriever):
    if profile == 'official':
        return
    if dataset == 'nq' and profile in TASK_PROMPTS and retriever in RETRIEVAL_GUIDANCE:
        return
    if dataset == 'triviaqa' and profile in QA_TASK_PROMPTS and retriever == 'bm25':
        return
    raise ValueError(f'Invalid TEACHER_TASK_PROMPT={profile} for {dataset} with {retriever}')


RETRIEVAL_GUIDANCE = {
    'dpr-nq': 'The search engine retrieves passages based on semantic relevance, so prefer clear, '
              'natural-language queries that preserve important entities and relationships.',
    'bm25': 'The search engine uses lexical matching, so preserve distinctive terms, entity names, '
            'and relevant relationships in your query.',
}


def teacher_task_prompt(question, allow_read, profile, retriever):
    if profile == 'official':
        return task_prompt(question, allow_read)
    if profile not in TASK_PROMPTS or retriever not in RETRIEVAL_GUIDANCE:
        raise ValueError('invalid QA teacher task prompt or retriever')
    return TASK_PROMPTS[profile].format(question=question, retrieval_guidance=RETRIEVAL_GUIDANCE[retriever])
