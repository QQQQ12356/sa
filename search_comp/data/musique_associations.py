"""Official MuSiQue held-out seed questions, frozen for cross-dataset isolation."""
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import unicodedata

from .openseeker import question_key

VERSION = 'musique-singlehop-isolation-v1'
REPO = 'qingfei1/R-Search_datasets'
REVISION = '0b1476360b0ba9d16e36fbedee35c25bba173432'
FILENAME = 'data/corpus/musique/dev_test_singlehop_questions_v1.0.json'
SHA256 = '013be00ab914799891e5ae40de6cdc1baf03aaffd1f3ce4bf0de796020069613'
OFFICIAL_URL = 'https://github.com/StonyBrookNLP/musique#data'


def association_key(text):
    """Match release formatting differences, without claiming semantic matching."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('association question must be nonempty text')
    text = unicodedata.normalize('NFKC', html.unescape(text)).casefold()
    tokens = re.findall(r'[^\W_]+', text, flags=re.UNICODE)
    if not tokens:
        raise ValueError('association question contains no words')
    return hashlib.sha256(' '.join(tokens).encode('utf-8')).hexdigest()


def parse_exclusions(filename, source):
    data = json.loads(Path(filename).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('natural_questions'), list) or not data['natural_questions']:
        raise ValueError('MuSiQue exclusions require the natural_questions seed group')
    keys, exact, ids, counts = set(), set(), {}, {}
    for name, rows in data.items():
        if not isinstance(rows, list):
            raise ValueError('invalid MuSiQue seed group')
        group_ids = set()
        for row in rows:
            if (not isinstance(row, dict) or type(row.get('id')) not in (int, str)
                    or not str(row['id']).strip()):
                raise ValueError('invalid MuSiQue seed identity')
            keys.add(association_key(row['question']))
            exact.add(question_key(row['question']))
            group_ids.add(str(row['id']))
        ids['nq' if name == 'natural_questions' else name] = sorted(group_ids)
        counts[name] = len(rows)
    return dict(version=VERSION, source=source, related_question_keys=sorted(keys),
                protected_question_keys=sorted(exact), source_ids=ids, counts=counts)


def download_exclusions(root):
    """Use a byte-pinned mirror of the official release file, not a live list."""
    from search_comp.offline.downloads import hub_file as hf_hub_download
    from search_comp.offline.assets import digest, dump
    raw = Path(root) / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    filename = raw / 'musique_dev_test_singlehop.json'
    manifest_path = raw / 'musique_associations.manifest.json'
    if manifest_path.exists():
        return load_exclusions(root, required=True)
    cached = Path(hf_hub_download(REPO, FILENAME, repo_type='dataset', revision=REVISION))
    if digest(cached) != SHA256:
        raise ValueError('official MuSiQue seed file checksum mismatch')
    source = dict(repo=REPO, revision=REVISION, filename=FILENAME, sha256=SHA256,
                  official_url=OFFICIAL_URL, distribution='byte-pinned release mirror')
    guard = parse_exclusions(cached, source)
    temporary = filename.with_suffix('.json.part')
    shutil.copyfile(cached, temporary)
    temporary.replace(filename)
    dump(manifest_path, dict(source, local_file=filename.name, version=VERSION))
    return guard


def load_exclusions(root, *, required=False):
    from search_comp.offline.assets import digest
    raw = Path(root) / 'raw'
    manifest_path = raw / 'musique_associations.manifest.json'
    if not manifest_path.exists():
        if required:
            raise ValueError('MuSiQue association exclusions missing; run PHASE=download-associations first')
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('repo') != REPO or manifest.get('revision') != REVISION or
            manifest.get('filename') != FILENAME or manifest.get('sha256') != SHA256 or
            manifest.get('version') != VERSION or manifest.get('local_file') != 'musique_dev_test_singlehop.json'):
        raise ValueError('MuSiQue association source identity changed')
    filename = raw / manifest['local_file']
    if digest(filename) != SHA256:
        raise ValueError('MuSiQue association exclusions checksum changed')
    return parse_exclusions(filename, {key: value for key, value in manifest.items()
                                      if key not in {'local_file', 'version'}})


def merge_guards(guards):
    """Embed guards in prepared data so mixing never needs a live download."""
    guards = [guard for guard in guards if guard]
    if not guards:
        return None
    keys, exact, sources, ids = set(), set(), {}, {}
    for guard in guards:
        if guard.get('version') != VERSION:
            raise ValueError('unsupported MuSiQue association isolation version')
        keys.update(guard['related_question_keys'])
        exact.update(guard.get('protected_question_keys', []))
        for name, values in guard['source_ids'].items():
            ids.setdefault(name, set()).update(values)
        evidence = guard.get('sources', [guard.get('source')])
        if not evidence:
            raise ValueError('missing MuSiQue association provenance')
        for source in evidence:
            if (not isinstance(source, dict) or source.get('sha256') != SHA256 or
                    source.get('repo') != REPO or source.get('revision') != REVISION or
                    source.get('filename') != FILENAME):
                raise ValueError('unverified MuSiQue association provenance')
            sources[json.dumps(source, sort_keys=True)] = source
    return dict(version=VERSION, related_question_keys=sorted(keys),
                protected_question_keys=sorted(exact), source_ids={k: sorted(v) for k, v in ids.items()},
                sources=[sources[k] for k in sorted(sources)])


class AssociationMatcher:
    def __init__(self, guard):
        self.keys = set(guard.get('related_question_keys', [])) if guard else set()
        self.ids = set(guard.get('source_ids', {}).get('nq', [])) if guard else set()

    def matches(self, row, dataset=None):
        if not self.keys and not self.ids:
            return False
        if association_key(row.get('question', row.get('query'))) in self.keys:
            return True
        dataset = dataset or row.get('upstream_dataset')
        if (dataset == 'nq' or row.get('source', '').split('/')[0] == 'nq-deepseek-trajectories'
                or row.get('original_nq_ids') or row.get('original_nq_id') is not None):
            candidates = [row.get('upstream_id'), row.get('original_nq_id'), row.get('example_id'),
                          *row.get('original_nq_ids', [])]
            return any(value is not None and str(value) in self.ids for value in candidates)
        return False
