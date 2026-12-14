"""Public QA releases used by the independent trajectory pipelines."""

REPO = 'RUC-NLPIR/FlashRAG_datasets'
REVISION = 'bcafb8dd07d453be3cbeeeb3f78be1841bddf92c'
CORPUS_FILE = 'retrieval-corpus/wiki18_100w.zip'
FORMAT = 'flashrag-open-qa-v1'
DATASETS = {
    'hotpotqa': ('train', 'dev'),
    'nq': ('train', 'dev', 'test'),
    'triviaqa': ('train', 'dev', 'test'),
    '2wikimultihopqa': ('train', 'dev'),
}
QA_BENCHMARKS = set(DATASETS) | {'musique'}
QA_SOURCES = {name: f'{name}-deepseek-trajectories' for name in QA_BENCHMARKS}


def evaluation_split(dataset):
    return 'test' if 'test' in DATASETS[dataset] else 'dev'


# Shared answer aliases for optional semantic evaluation.
ALIAS_JUDGE_DATASETS = frozenset({'nq', 'triviaqa'})
