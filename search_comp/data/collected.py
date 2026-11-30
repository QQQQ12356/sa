"""Identity of locally collected teacher trajectories; never alias upstream SFT."""

SOURCE = 'browsecomp-plus-deepseek-trajectories'


def normalize_collected(row, source=SOURCE, index=0):
    from .openseeker import VERSION, question_key, validate
    if row.get('source') != SOURCE or row.get('protocol') != VERSION:
        raise ValueError('expected verified collected trajectory identity')
    if (row.get('status') != 'completed' or row.get('correctness') != 'Correct'
            or row.get('judge_score') != 1):
        raise ValueError('only completed, locally verified correct trajectories may train')
    if row.get('question_id') != question_key(row['question']):
        raise ValueError('collected question identity differs from the original question')
    validate(row)
    return row
