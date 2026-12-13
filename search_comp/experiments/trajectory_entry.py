"""Typed settings shared by independent, editable trajectory launchers."""

COLLECT_SCHEMA = {'PROFILE': {'env': 'SA_PROFILE', 'type': 'str'},
 'BENCHMARK_DIR': {'env': 'SA_BENCHMARK_DIR', 'type': 'str'},
 'PROMPT_DATA': {'env': 'SA_PROMPT_DATA', 'type': 'optional'},
 'TOKENIZER_PATH': {'env': 'SA_TOKENIZER_PATH', 'type': 'str'},
 'SNIPPET_TOKENIZER_PATH': {'env': 'SA_SNIPPET_TOKENIZER_PATH', 'type': 'optional'},
 'TARGET_COUNT': {'env': 'SA_TARGET_COUNT', 'type': 'int'},
 'MAX_QUESTIONS': {'env': 'SA_MAX_QUESTIONS', 'type': 'int'},
 'WORKERS': {'env': 'SA_WORKERS', 'type': 'int'},
 'PROGRESS_INTERVAL': {'env': 'SA_PROGRESS_INTERVAL', 'type': 'float'},
 'RETRY_FAILED': {'env': 'SA_RETRY_FAILED', 'type': 'bool'},
 'CANDIDATE_ORDER': {'env': 'SA_CANDIDATE_ORDER', 'type': 'str'},
 'QUESTION_RETRIES': {'env': 'SA_QUESTION_RETRIES', 'type': 'int'},
 'MAX_RECOVERABLE_TOOL_ERRORS': {'env': 'SA_MAX_RECOVERABLE_TOOL_ERRORS', 'type': 'int'},
 'MAX_CONSECUTIVE_TOOL_ERRORS': {'env': 'SA_MAX_CONSECUTIVE_TOOL_ERRORS', 'type': 'int'},
 'TEACHER_URL': {'env': 'SA_TEACHER_URL', 'type': 'str'},
 'TEACHER_MODEL': {'env': 'SA_TEACHER_MODEL', 'type': 'str'},
 'THINKING': {'env': 'SA_THINKING', 'type': 'str'},
 'EFFORT': {'env': 'SA_EFFORT', 'type': 'str'},
 'TEMPERATURE': {'env': 'SA_TEMPERATURE', 'type': 'float'},
 'TOP_P': {'env': 'SA_TOP_P', 'type': 'float'},
 'MAX_TOKENS': {'env': 'SA_MAX_TOKENS', 'type': 'int'},
 'MAX_TOTAL_TOKENS': {'env': 'SA_MAX_TOTAL_TOKENS', 'type': 'int'},
 'MAX_TURNS': {'env': 'SA_MAX_TURNS', 'type': 'int'},
 'MAX_HISTORY_CHARS': {'env': 'SA_MAX_HISTORY_CHARS', 'type': 'int'},
 'TIMEOUT': {'env': 'SA_TIMEOUT', 'type': 'float'},
 'ATTEMPTS': {'env': 'SA_ATTEMPTS', 'type': 'int'},
 'RETRIEVER': {'env': 'SA_RETRIEVER', 'type': 'str'},
 'VECTOR_INDEX_DIR': {'env': 'SA_VECTOR_INDEX_DIR', 'type': 'optional'},
 'EMBEDDING_MODEL_PATH': {'env': 'SA_EMBEDDING_MODEL_PATH', 'type': 'optional'},
 'EMBEDDING_DEVICE': {'env': 'SA_EMBEDDING_DEVICE', 'type': 'str'},
 'VERIFY_INDEX': {'env': 'SA_VERIFY_INDEX', 'type': 'bool'},
 'TOPK': {'env': 'SA_TOPK', 'type': 'int'},
 'SNIPPET_TOKENS': {'env': 'SA_SNIPPET_TOKENS', 'type': 'int'},
 'READ_TOKENS': {'env': 'SA_READ_TOKENS', 'type': 'int'},
 'TOOL_COUNT': {'env': 'SA_TOOL_COUNT', 'type': 'int'},
 'ENVIRONMENT__HF_HUB_OFFLINE': {'env': 'HF_HUB_OFFLINE', 'type': 'str'}}

ALLOW_VISIT = {'env': 'SA_ALLOW_VISIT', 'type': 'bool'}
OFFICIAL_COLLECT_SCHEMA = dict(COLLECT_SCHEMA, ALLOW_VISIT=ALLOW_VISIT,
                                TEACHER_PROTOCOL={'env': 'SA_TEACHER_PROTOCOL', 'type': 'str'})

# HotpotQA reuses the local BM25 corpus and uses the native official teacher.
HOTPOT_COLLECT_SCHEMA = {key: value for key, value in COLLECT_SCHEMA.items() if key not in {
    'PROMPT_DATA', 'TOKENIZER_PATH', 'TOPK', 'SNIPPET_TOKENS', 'READ_TOKENS',
    'RETRIEVER', 'VECTOR_INDEX_DIR', 'EMBEDDING_MODEL_PATH', 'EMBEDDING_DEVICE',
    'MAX_RECOVERABLE_TOOL_ERRORS', 'MAX_CONSECUTIVE_TOOL_ERRORS'}}
HOTPOT_COLLECT_SCHEMA['ALLOW_VISIT'] = ALLOW_VISIT
HOTPOT_COLLECT_SCHEMA['QUESTIONS_DIR'] = {'env': 'SA_QUESTIONS_DIR', 'type': 'str'}

HOTPOT_QUESTIONS_SCHEMA = {
    'PHASE': {'env': 'SA_PHASE', 'type': 'str'},
    'PROFILE': {'env': 'SA_PROFILE', 'type': 'str'},
    'BENCHMARK_DIR': {'env': 'SA_BENCHMARK_DIR', 'type': 'str'},
    'DATA': {'env': 'SA_DATA', 'type': 'optional'},
    'REVISION': {'env': 'SA_REVISION', 'type': 'optional'},
    'COVERAGE_POLICY': {'env': 'SA_COVERAGE_POLICY', 'type': 'str'},
    'PROTECTED_QUESTIONS': {'env': 'SA_PROTECTED_QUESTIONS', 'type': 'list'},
    'ENVIRONMENT__HF_HUB_OFFLINE': {'env': 'HF_HUB_OFFLINE', 'type': 'str'},
}

MUSIQUE_COLLECT_SCHEMA = dict(HOTPOT_COLLECT_SCHEMA)
MUSIQUE_ASSETS_SCHEMA = {
    key: {'env': 'SA_' + key, 'type': kind} for key, kind in {
        'VERSION': 'str', 'PHASE': 'str', 'REVISION': 'optional', 'TITLE_WEIGHT': 'float',
        'INDEX_REPO': 'optional', 'INDEX_REVISION': 'optional'}.items()
}
MUSIQUE_QUESTIONS_SCHEMA = {
    key: {'env': 'SA_' + key, 'type': kind} for key, kind in {
        'PROFILE': 'str', 'BENCHMARK_DIR': 'str', 'HOPS': 'list', 'COVERAGE_POLICY': 'str',
        'PROTECTED_QUESTIONS': 'list', 'SELECTION': 'str', 'SEED': 'int', 'LIMIT': 'int'}.items()
}
for _schema in (MUSIQUE_ASSETS_SCHEMA, MUSIQUE_QUESTIONS_SCHEMA):
    _schema['ENVIRONMENT__HF_HUB_OFFLINE'] = {'env': 'HF_HUB_OFFLINE', 'type': 'str'}

BROWSER_COLLECT_SCHEMA = {key: value for key, value in COLLECT_SCHEMA.items()
                          if key not in {'PROMPT_DATA', 'TOKENIZER_PATH', 'SNIPPET_TOKENIZER_PATH',
                                         'SNIPPET_TOKENS', 'READ_TOKENS'}}
BROWSER_COLLECT_SCHEMA.update({
    'PROMPT_DATE': {'env': 'SA_PROMPT_DATE', 'type': 'optional'},
})

JUDGE_SCHEMA = {'COLLECTION_DIR': {'env': 'SA_COLLECTION_DIR', 'type': 'str'},
 'RUN_NAME': {'env': 'SA_RUN_NAME', 'type': 'str'},
 'URLS': {'env': 'SA_URLS', 'type': 'str'},
 'MODEL': {'env': 'SA_MODEL', 'type': 'str'},
 'WORKERS': {'env': 'SA_WORKERS', 'type': 'int'},
 'ATTEMPTS': {'env': 'SA_ATTEMPTS', 'type': 'int'},
 'MAX_TOKENS': {'env': 'SA_MAX_TOKENS', 'type': 'int'},
 'TIMEOUT': {'env': 'SA_TIMEOUT', 'type': 'float'},
 'ENABLE_THINKING': {'env': 'SA_ENABLE_THINKING', 'type': 'bool'},
 'ENVIRONMENT__HF_HUB_OFFLINE': {'env': 'HF_HUB_OFFLINE', 'type': 'str'}}

PREPARE_SCHEMA = {'ERROR_METRIC': {'env': 'SA_ERROR_METRIC', 'type': 'str'},
 'ERROR_KEEP_RATIOS': {'env': 'SA_ERROR_KEEP_RATIOS', 'type': 'dict'},
 'ERROR_SAMPLE_SPLITS': {'env': 'SA_ERROR_SAMPLE_SPLITS', 'type': 'list'},
 'SAMPLE_SEED': {'env': 'SA_SAMPLE_SEED', 'type': 'int'},
 'RECOVERY_POLICY': {'env': 'SA_RECOVERY_POLICY', 'type': 'str'},
 'INPUTS': {'env': 'SA_INPUTS', 'type': 'list'},
 'PROFILE': {'env': 'SA_PROFILE', 'type': 'str'},
 'MODELS': {'env': 'SA_MODELS', 'type': 'list'},
 'MIN_LENGTH': {'env': 'SA_MIN_LENGTH', 'type': 'int'},
 'MAX_LENGTH': {'env': 'SA_MAX_LENGTH', 'type': 'int'},
 'WORKERS': {'env': 'SA_WORKERS', 'type': 'int'},
 'SEED': {'env': 'SA_SEED', 'type': 'int'},
 'VAL_FRACTION': {'env': 'SA_VAL_FRACTION', 'type': 'float'},
 'TEST_FRACTION': {'env': 'SA_TEST_FRACTION', 'type': 'float'},
 'ENVIRONMENT__HF_HUB_OFFLINE': {'env': 'HF_HUB_OFFLINE', 'type': 'str'}}


def run_entry(filename, schema, operation, **fixed):
    from .shell_config import load_settings
    settings = {key.lower(): value for key, value in load_settings(filename, schema).items()}
    return operation(**fixed, **settings)
