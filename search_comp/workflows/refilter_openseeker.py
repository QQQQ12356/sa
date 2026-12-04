#!/usr/bin/env python
"""Create a new length-limited dataset from measured normalized JSONL, without retokenizing.
Uses the exact tokenizer fingerprints recorded by prepare_openseeker.py.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from search_comp.data.selection import selection_from_args




def run(args):
    from search_comp.experiments.validation import ConfigError
    p = ConfigError()
    selection=selection_from_args(args)
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    from search_comp.data.collected import SOURCE as COLLECTED
    if manifest.get('arguments', {}).get('source') == COLLECTED:
        p.error('collected trajectory quality must be reselected with 40 and a new PROFILE; preserve its bucket and supervision contract')
    from search_comp.data.openseeker import VERSION
    from search_comp.data.qwen_native import VERSION as NATIVE_VERSION
    if manifest.get('protocol') not in {VERSION, NATIVE_VERSION}:
        p.error('unsupported protocol/lengths: rerun scripts/data/sh/20_prepare_openseeker.sh 或 21_prepare_research.py from original raw/v3 data')
    options=dict(manifest['arguments'])
    options.update({k: v for k, v in vars(args).items() if k not in ('prepared', 'output')})
    # Published split membership must be retained: recover from original input paths.
    from search_comp.workflows.prepare_openseeker import row_adapter, rows
    prompt_options = {key: options[key] for key in ('system_prompt_mode', 'main_prompt_mode', 'planner_prompt_mode')
                      if key in options}
    adapter = row_adapter(options.get('source'), prompt_options or 'normalized')
    fixed={}
    for s in options['input']:
        path=Path(s)
        if path.stem in ('val','validation','test'):
            for i,row in enumerate(rows(path)):
                try:fixed[adapter(row,options['source'],i)['question_id']]='test' if path.stem=='test' else 'validation'
                except (ValueError,TypeError,KeyError):pass
    if args.tokenizer and args.tokenizer not in manifest['tokenizers']:
        p.error('requested tokenizer was not measured')
    args.output.mkdir(parents=True,exist_ok=False)
    handles={s:(args.output/f'{s}.jsonl').open('w') for s in ('train','validation','test','rejected')}
    counts=Counter();seen=set()
    try:
        with (args.prepared/'normalized.jsonl').open() as source:
            for line in source:
                row=json.loads(line);counts['input']+=1;key=row['question_id'];reason=None
                reason=selection.rejection(row)
                if not reason and key in seen: reason='duplicate_question'
                if reason:
                    counts[reason]+=1
                    handles['rejected'].write(json.dumps(dict(id=row['id'],reason=reason))+'\n')
                    continue
                seen.add(key)
                u=int(hashlib.sha256(f"{options['seed']}:{key}".encode()).hexdigest()[:12],16)/16**12
                split=fixed.get(key) or ('test' if u<options['test_fraction'] else
                      'validation' if u<options['test_fraction']+options['val_fraction'] else 'train')
                if args.split_mode == 'train': split='train'
                handles[split].write(line);counts[split]+=1
    finally:
        for f in handles.values():f.close()
    result=dict(protocol=manifest['protocol'],parent=str(args.prepared.resolve()),tokenizers=manifest['tokenizers'],
                arguments={**options,'max_length':args.max_length},counts=dict(counts),
                note='Derived selection; normalized full data and length distributions remain in parent.')
    for key in ('training_only', 'adapter_version', 'prompt_modes', 'collection_evidence',
                'native_system', 'native_encoding', 'native_environment'):
        if key in manifest:
            result[key] = manifest[key]
    (args.output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
