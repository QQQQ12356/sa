"""Coordinator-owned collection progress; workers publish small events only."""
from queue import SimpleQueue
import time

from .runtime import write_json


class UsageCounter:
    """Keep absent cache telemetry distinct from a reported zero-hit request."""
    def __init__(self):
        self.totals = dict(requests=0, prompt_tokens=0, completion_tokens=0,
                           prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=0,
                           cache_reported_requests=0, prompt_reported_requests=0)

    def add(self, usage):
        self.totals['requests'] += 1
        if not isinstance(usage, dict):
            return
        valid = {key: value for key, value in usage.items() if type(value) is int and value >= 0}
        for key in ('prompt_tokens', 'completion_tokens'):
            self.totals[key] += valid.get(key, 0)
        self.totals['prompt_reported_requests'] += 'prompt_tokens' in valid
        if all(key in valid for key in ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens')):
            self.totals['cache_reported_requests'] += 1
            for key in ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'):
                self.totals[key] += valid[key]

    def snapshot(self):
        total = self.totals['prompt_cache_hit_tokens'] + self.totals['prompt_cache_miss_tokens']
        rate = self.totals['prompt_cache_hit_tokens'] / total if total else None
        return dict(self.totals, cache_hit_rate=rate)


class CollectionProgress:
    def __init__(self, directory, target, completed, interval, *, archive=None, emit=None, clock=time.monotonic):
        self.directory, self.target, self.reused = directory, target, completed
        self.completed, self.failed, self.finished = completed, 0, 0
        self.interval, self.clock = interval, clock
        self.started = clock()
        self.last_report = self.started
        self.events = SimpleQueue()
        self.active = {}
        self.started_questions = set()
        self.usage = UsageCounter()
        self.tool_error_counts = {}
        self.tool_timing = {}
        self.emit = emit or (lambda line: print(line, flush=True))
        self.archive = archive
        self.tick(force=True)

    def event(self, key, event, **fields):
        self.events.put((key, event, fields))

    def start(self, key, question_id):
        self.started_questions.add(key)
        self.active[key] = dict(id=str(question_id), stage='queued', turn=0, since=self.clock())

    def finish(self, key, result):
        self.active.pop(key, None)
        self.finished += 1
        self.completed += result['status'] == 'completed'
        self.failed += result['status'] != 'completed'

    def tick(self, *, force=False, status='running'):
        # Only the coordinator drains events or writes progress.json / console output.
        while not self.events.empty():
            key, event, fields = self.events.get()
            if event == 'response':
                self.usage.add(fields.get('usage'))
            if event == 'tool_call_error':
                code = fields['error']
                self.tool_error_counts[code] = self.tool_error_counts.get(code, 0) + 1
            if event == 'tools_done':
                for name, value in fields.get('timing', {}).items():
                    self.tool_timing[name] = self.tool_timing.get(name, 0) + value
            state = self.active.get(key)
            if state is not None:
                state.update(stage=event, turn=fields.get('turn', state['turn']), since=self.clock())
        now = self.clock()
        if not force and now - self.last_report < self.interval:
            return None
        elapsed = max(0, now - self.started)
        added = self.completed - self.reused
        remaining = max(0, self.target - self.completed)
        eta = elapsed * remaining / added if added and remaining else 0.0 if not remaining else None
        active = [dict(state, stage_seconds=max(0, now - state['since'])) for state in self.active.values()]
        usage = self.usage.snapshot()
        report = dict(status=status, completed=self.completed, target=self.target,
                      unique_questions_this_run=len(self.started_questions),
                      reused=self.reused, finished_this_run=self.finished, failed_this_run=self.failed,
                      in_flight=len(active), elapsed_seconds=elapsed, eta_seconds=eta,
                      recovered_tool_errors=sum(self.tool_error_counts.values()),
                      tool_error_counts=dict(self.tool_error_counts),
                      active=[{k: v for k, v in state.items() if k != 'since'} for state in active], usage=usage,
                      tool_timing=dict(self.tool_timing))
        write_json(self.directory / 'progress.json', report)
        if self.archive is not None:
            write_json(self.archive / 'progress.json', report)
        cache = f'{usage["cache_hit_rate"]:.1%}' if usage['cache_hit_rate'] is not None else 'unknown'
        eta_text = f'{eta:.0f}s' if eta is not None else 'unknown'
        stages = ','.join(f'{s["id"]}:{s["stage"]}/t{s["turn"]}/{s["stage_seconds"]:.0f}s' for s in active[:5]) or '-'
        self.emit(f'[collect] completed={self.completed}/{self.target} ({min(1, self.completed / self.target):.1%}) '
                  f'questions_this_run={len(self.started_questions)} '
                  f'reused={self.reused} finished={self.finished} failed={self.failed} in_flight={len(active)} '
                  f'elapsed={elapsed:.0f}s eta={eta_text} requests={usage["requests"]} '
                  f'input_tokens={usage["prompt_tokens"]} '
                  f'cache_hit={usage["prompt_cache_hit_tokens"]} cache_miss={usage["prompt_cache_miss_tokens"]} '
                  f'cache_rate={cache} cache_reported={usage["cache_reported_requests"]}/{usage["requests"]} '
                  f'lock_wait={self.tool_timing.get("lock_wait_seconds", 0):.2f}s '
                  f'sql_rank={self.tool_timing.get("sql_rank_seconds", 0):.2f}s '
                  f'doc_fetch={self.tool_timing.get("document_fetch_seconds", 0):.2f}s '
                  f'doc_read={self.tool_timing.get("document_read_seconds", 0):.2f}s '
                  f'output_tokens={usage["completion_tokens"]} active={stages} status={status}')
        self.last_report = now
        return report
