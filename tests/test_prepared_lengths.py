"""Final length summaries use retained rows and weight splits by sample count."""
import json

import pytest

from search_comp.workflows.prepare_openseeker import prepared_length_statistics


@pytest.mark.parametrize('empty', [False, True])
def test_final_lengths_multiple_tokenizers_empty_splits_and_weighted_mean(tmp_path, empty):
    for split, totals in [('train', [] if empty else [100, 300]),
                          ('validation', [] if empty else [800]), ('test', [])]:
        records = [dict(lengths={model: dict(total=n * factor, observations=n * factor // 2,
                                             assistant=n * factor // 4)
                                for model, factor in [('first', 1), ('second', 2)]}) for n in totals]
        (tmp_path / f'{split}.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
    # Pre-filter data must not affect the result.
    (tmp_path / 'normalized.jsonl').write_text(json.dumps(dict(lengths={'first': {'total': 999999}})))
    report = prepared_length_statistics(tmp_path, ['first', 'second'])
    assert report['unit'] == 'tokens'
    assert report['all']['count'] == (0 if empty else 3)
    assert report['splits']['test']['distributions']['first/total'] == {'n': 0}
    if empty:
        assert all(value == {'n': 0} for value in report['all']['distributions'].values())
    else:
        assert report['splits']['train']['distributions']['first/total']['mean'] == 200
        assert report['all']['distributions']['first/total']['mean'] == 400
        assert report['all']['distributions']['second/total']['mean'] == 800
        assert report['all']['distributions']['first/observations']['mean'] == 200
        assert report['all']['distributions']['first/assistant']['mean'] == 100
        assert report['all']['distributions']['first/total']['p50'] == 300
