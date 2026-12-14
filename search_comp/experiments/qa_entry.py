"""Thin launch contracts for per-dataset scripts; defaults live in Bash."""
import os

from search_comp.data.qa_registry import ALIAS_JUDGE_DATASETS

from .offline_entry import launcher_schema
from .shell_config import load_settings
from .trajectory_entry import COLLECT_SCHEMA as TEACHER_SCHEMA
from .trajectory_entry import (HOTPOT_COLLECT_SCHEMA, JUDGE_SCHEMA, MUSIQUE_ASSETS_SCHEMA,
                               MUSIQUE_QUESTIONS_SCHEMA, PREPARE_SCHEMA)

ASSETS_SCHEMA = dict(MUSIQUE_ASSETS_SCHEMA, CORPUS_LIMIT={'env': 'SA_CORPUS_LIMIT', 'type': 'int'})
ASSETS_SCHEMA.update({name: {'env': 'SA_' + name, 'type': kind} for name, kind in {
    'CORPUS_SOURCE': 'str', 'CORPUS_REVISION': 'optional', 'CORPUS_PATH': 'optional',
    'CORPUS_CHUNK_WORDS': 'int'}.items()})
QUESTIONS_SCHEMA = {k: v for k, v in MUSIQUE_QUESTIONS_SCHEMA.items() if k not in {'HOPS', 'COVERAGE_POLICY'}}
COLLECT_SCHEMA = HOTPOT_COLLECT_SCHEMA
QA_COLLECT_SCHEMA = dict(COLLECT_SCHEMA, RETRIEVER=TEACHER_SCHEMA["RETRIEVER"])
QA_COLLECT_SCHEMA['TEACHER_TASK_PROMPT'] = {'env': 'SA_TEACHER_TASK_PROMPT', 'type': 'str'}
NQ_COLLECT_SCHEMA = dict(QA_COLLECT_SCHEMA)
for field in ('VECTOR_INDEX_DIR', 'EMBEDDING_MODEL_PATH', 'EMBEDDING_DEVICE'):
    NQ_COLLECT_SCHEMA[field] = TEACHER_SCHEMA[field]
QA_PREPARE_SCHEMA = dict(PREPARE_SCHEMA)
QA_PREPARE_SCHEMA['TRAJECTORY_QUALITY_FILTER'] = {'env': 'SA_TRAJECTORY_QUALITY_FILTER', 'type': 'dict'}
NQ_PREPARE_SCHEMA = QA_PREPARE_SCHEMA
DPR_SCHEMA = {key: {'env': 'SA_' + key, 'type': kind} for key, kind in {
    'PHASE': 'str', 'BENCHMARK_DIR': 'str', 'VECTOR_INDEX_DIR': 'optional'}.items()}
DPR_SCHEMA['ENVIRONMENT__HF_HUB_OFFLINE'] = {'env': 'HF_HUB_OFFLINE', 'type': 'str'}
MIX_SCHEMA = {name: {'env': 'SA_' + name, 'type': kind} for name, kind in {
    'DATASETS': 'dict', 'PROFILE': 'str', 'TOKENIZER': 'str', 'MAX_LENGTH': 'int',
    'RATIO': 'str', 'SEED': 'int'}.items()}


def evaluation_schema(method, dataset=None):
    schema = {k: v for k, v in launcher_schema(method, 'browsecomp-plus').items()
              if (dataset in ALIAS_JUDGE_DATASETS or not k.startswith('JUDGE__')) and k != 'GENERATION__PROMPT_DATE'}
    if dataset in ALIAS_JUDGE_DATASETS:
        schema.update({k: v for k, v in launcher_schema(method, 'hotpotqa').items()
                       if k.startswith('JUDGE__')})
    return schema


def evaluate_dataset(*, method, dataset, filename, schema):
    from .benchmarks import run_offline_benchmark
    settings = load_settings(filename, schema)
    generation = settings['GENERATION']
    retrievers = {'bm25', 'dpr-nq'} if dataset == 'nq' else {'bm25'}
    if (generation['prompt_profile'] != 'official' or
            generation['retriever'] not in retrievers or generation['topk'] != 5 or
            generation['snippet_tokens'] != 512 or generation['observation_window'] != 0 or
            settings['PROMPT_DATA']):
        raise ValueError('QA evaluation requires official or official-read, BM25 (NQ also supports dpr-nq), '
                         'top-5/512, no prompt override/window')
    if 'SA_SERVE_PORT' in os.environ and method in {'plain', 'baseline'}:
        from .vllm_serve import serve
        return serve(method, settings)
    if dataset != 'musique' and not settings['EVALUATION_DIR']:
        from search_comp.offline.qa import prepared_environment
        from .runtime import path
        prepared_environment(path(settings['BENCHMARK_DIR']), dataset)
    judge = settings.pop('JUDGE', dict(llm_judge=False, judge_model=None))
    return run_offline_benchmark(method=method, benchmark=dataset, judge=judge,
                                **{key.lower(): value for key, value in settings.items()})
