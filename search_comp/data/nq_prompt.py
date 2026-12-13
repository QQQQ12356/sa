"""Versioned user instructions for native NQ collection."""

from .browsecomp_plus_official import task_prompt

NQ_EFFICIENT_V2 = """You are an efficient search agent answering factual questions using a document search engine.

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

RETRIEVAL_GUIDANCE = {
    'dpr-nq': 'The search engine retrieves passages based on semantic relevance, so prefer clear, '
              'natural-language queries that preserve important entities and relationships.',
    'bm25': 'The search engine uses lexical matching, so preserve distinctive terms, entity names, '
            'and relevant relationships in your query.',
}


def teacher_task_prompt(question, allow_read, profile, retriever):
    if profile == 'official':
        return task_prompt(question, allow_read)
    if profile != 'nq-efficient-v2' or retriever not in RETRIEVAL_GUIDANCE:
        raise ValueError('invalid NQ teacher task prompt or retriever')
    return NQ_EFFICIENT_V2.format(question=question, retrieval_guidance=RETRIEVAL_GUIDANCE[retriever])
