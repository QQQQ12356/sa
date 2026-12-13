"""Local search/visit with bounded observations and retrieval traces."""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import nullcontext
from copy import copy
import json
import time
from urllib.parse import unquote
from search_comp.data.agent_prompt import build_system_prompt

SYSTEM_PROMPT = build_system_prompt(local=True)
HOTPOT_INSTRUCTION = '''For the final answer, return a JSON object inside <answer>...</answer>:
{"answer": "a short exact answer", "sp": [["Document title", 0]]}.
sp contains ONLY sentence references that support your answer, using the displayed zero-based sentence IDs.
If you cannot identify supporting sentences, use an empty sp array. Do not copy whole passages into answer.
'''
BCP_INSTRUCTION = "Give a clear final answer and cite supporting document IDs using [docid]."


class LocalTools:
    def __init__(self, index, tokenizer, topk=5, snippet_tokens=512, read_tokens=4096,
                 allow_visit=True, max_calls=200):
        self.index, self.tokenizer = index, tokenizer
        self.topk, self.snippet_tokens, self.read_tokens = topk, snippet_tokens, read_tokens
        self.allow_visit, self.max_calls = allow_visit, max_calls
        self.reset()

    def reset(self):
        self.retrieved = set()
        self.visited = set()
        self.counts = Counter()
        self.trace = []

    def clip(self, value, budget):
        tokens = self.tokenizer.encode(value, add_special_tokens=False)
        return self.tokenizer.decode(tokens[:budget], skip_special_tokens=False)

    def render(self, doc, budget):
        if doc["sentences"]:
            body = "\n".join(f"[{index}] {sentence}" for index, sentence in enumerate(doc["sentences"]))
        else:
            body = doc["text"]
        return dict(docid=doc["docid"], title=doc["title"], url=doc["url"],
                    source_url=doc["source_url"], text=self.clip(body, budget))

    def search(self, query):
        if not isinstance(query, list) or not query or any(not isinstance(q, str) or not q.strip() for q in query):
            raise ValueError("search.query must be a nonempty array of nonempty strings")
        if len(query) > 16:
            raise ValueError("at most 16 queries per search call")
        batches = []
        for value in query:
            docs = self.index.search(value, self.topk)
            docids = [doc["docid"] for doc in docs]
            self.retrieved.update(docids)
            self.trace.append(dict(query=value, ranked_docids=docids))
            batches.append(dict(query=value, results=[self.render(doc, self.snippet_tokens) for doc in docs]))
        return json.dumps(batches, ensure_ascii=False)

    def visit(self, url, goal):
        if not self.allow_visit:
            raise ValueError("visit disabled in search-only protocol")
        urls = [url] if isinstance(url, str) else url
        if not isinstance(urls, list) or not urls or len(urls) > 16 or not isinstance(goal, str):
            raise ValueError("visit requires 1..16 local URLs and a goal string")
        results = []
        for value in urls:
            if not isinstance(value, str) or not value.startswith("local://"):
                raise ValueError("visit only reads local://docid; external URLs are forbidden")
            docid = unquote(value[len("local://"):])
            doc = self.index.get(docid)
            self.visited.add(docid)
            results.append(self.render(doc, self.read_tokens))
        # goal is accepted for compatibility; no LLM summarization or answer-based filtering.
        return json.dumps(results, ensure_ascii=False)

    def execute(self, calls):
        from search_comp.evaluation.tool_agent import Registry, ToolError
        if sum(self.counts.values()) + len(calls) > self.max_calls:
            raise ToolError("local tool-call budget exhausted")
        handlers = {"search": self.search, "visit": self.visit}
        for call in calls:
            self.counts[call["name"]] += 1
        return Registry(handlers).execute(calls)


class OriginalLocalTools(LocalTools):
    """Execute export tool names without rewriting the preserved system or actions."""

    def __init__(self, *args, search_lock=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_lock = search_lock if search_lock is not None else nullcontext()

    def search_original(self, query=None, user_query=None):
        value = query if query is not None else user_query
        queries = [value] if isinstance(value, str) else value
        # The original tools expose one ranked result list for a single query.
        batches = json.loads(super().search(queries))
        return batches[0]['results'] if isinstance(value, str) else batches

    def get_document(self, docid):
        if not self.allow_visit:
            raise ValueError('document reading disabled')
        docid = str(docid)
        document = self.index.get(docid)
        self.visited.add(docid)
        return self.render(document, self.read_tokens)

    def crawl_webpage(self, url):
        if not self.allow_visit:
            raise ValueError('document reading disabled')
        documents = getattr(self.index, 'documents', self.index)
        document = documents.get_url(url)
        if document is None:
            raise ValueError('URL is not in the fixed local corpus')
        self.visited.add(document['docid'])
        return self.render(document, self.read_tokens)

    def execute(self, calls):
        from search_comp.evaluation.tool_agent import Registry, ToolError
        if sum(self.counts.values()) + len(calls) > self.max_calls:
            raise ToolError('local tool-call budget exhausted')
        handlers = {'search': self.search_original, 'web_search': self.search_original,
                    'get_document': self.get_document, 'crawl_webpage': self.crawl_webpage,
                    'visit': lambda url, goal: self.crawl_webpage(url)}
        for call in calls:
            self.counts[call['name']] += 1
        with self.search_lock:
            return Registry(handlers).execute(calls)


class OfficialLocalTools(OriginalLocalTools):
    """Official task semantics: five prefix snippets, optional full document by ID."""

    def __init__(self, *args, snippet_tokenizer, **kwargs):
        super().__init__(*args, **kwargs)
        self.snippet_tokenizer = snippet_tokenizer

    def reset(self):
        super().reset()
        self._document_cache = OrderedDict()
        self.timings = dict(lock_wait_seconds=0.0, search_seconds=0.0, sql_rank_seconds=0.0,
                            document_fetch_seconds=0.0, document_read_seconds=0.0,
                            search_calls=0, document_read_calls=0, document_cache_hits=0)

    batch_pool = None

    def _execute_isolated(self, call):
        # Share only read-only dependencies. Merge mutable state on the rollout thread.
        local = copy(self)
        local.reset()
        started = time.perf_counter()
        try:
            result, error = local.execute([call]), None
        except Exception as exc:
            result, error = None, exc
        return local, result, error, time.perf_counter() - started

    def ordered_calls(self, calls):
        """For prevalidated native calls, yield parallel results or None for inline execution."""
        pos = 0
        while pos < len(calls):
            first = calls[pos]
            name = first['name']
            pair = calls[pos:pos + 2]
            parallel = (self.batch_pool is not None and len(pair) == 2
                        and pair[1]['name'] == name and getattr(self.index, 'concurrent_search', False) is True)
            if parallel and name == 'get_document':
                ids = {str(item['arguments']['docid']) for item in pair}
                documents = getattr(self.index, 'documents', self.index)
                parallel = (getattr(documents, 'concurrent_search', False) is True
                            and len(ids) == 2 and not any(key in self._document_cache for key in ids))
            if not parallel:
                yield None
                pos += 1
                continue

            pending = [self.batch_pool.submit(self._execute_isolated, call) for call in pair]
            for future in pending:
                local, result, error, elapsed = future.result()
                self.counts.update(local.counts)
                self.retrieved.update(local.retrieved)
                self.visited.update(local.visited)
                self.trace.extend(local.trace)
                for doc in local._document_cache.values():
                    self._remember(doc)
                for key, value in local.timings.items():
                    self.timings[key] += value
                yield result, error, elapsed
            pos += 2

    def _index_call(self, kind, action):
        # Other backends (including a shared embedding encoder) retain their
        # search lock. SQLite's per-worker connections need no tool-level lock.
        backend = getattr(self.index, 'documents', self.index) if kind == 'document_read' else self.index
        concurrent = getattr(backend, 'concurrent_search', False) is True
        waiting = time.perf_counter()
        with nullcontext() if concurrent else self.search_lock:
            started = time.perf_counter()
            if not concurrent:
                self.timings['lock_wait_seconds'] += started - waiting
            try:
                return action()
            finally:
                self.timings[kind + '_seconds'] += time.perf_counter() - started

    def _remember(self, doc):
        self._document_cache[doc['docid']] = doc
        self._document_cache.move_to_end(doc['docid'])
        if len(self._document_cache) > 128:
            self._document_cache.popitem(last=False)

    def search(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('official search.query must be a nonempty string')
        search = getattr(self.index, 'search_with_scores', self.index.search)
        self.timings['search_calls'] += 1
        docs = self._index_call('search', lambda: search(query, 5))
        sql_timing = getattr(self.index, 'last_search_timing', {})
        if isinstance(sql_timing, dict):
            for key in ('sql_rank_seconds', 'document_fetch_seconds'):
                self.timings[key] += sql_timing.get(key, 0.0)
        ids = [doc['docid'] for doc in docs]
        self.retrieved.update(ids)
        self.trace.append(dict(query=query, ranked_docids=ids))
        results = []
        for doc in docs:
            self._remember(doc)
            text = doc.get('raw_text', doc['text'])
            tokens = self.snippet_tokenizer.encode(text, add_special_tokens=False)
            snippet = (self.snippet_tokenizer.decode(tokens[:512], skip_special_tokens=True)
                       if len(tokens) > 512 else text)
            result = dict(docid=doc['docid'], snippet=snippet)
            if doc.get('score') is not None:
                result['score'] = float(doc['score'])
            results.append(result)
        return results

    def get_document(self, docid):
        if not self.allow_visit:
            raise ValueError('get_document disabled in official search-only profile')
        docid = str(docid)
        self.timings['document_read_calls'] += 1
        documents = getattr(self.index, 'documents', self.index)
        if getattr(documents, 'manifest', {}).get('reading_context'):
            from .passage_context import context_response
            passages = self._index_call('document_read', lambda: documents.get_context(docid))
            self.visited.update(p['docid'] for p in passages)
            return context_response(docid, passages)
        if docid in self._document_cache:
            document = self._document_cache[docid]
            self._document_cache.move_to_end(docid)
            self.timings['document_cache_hits'] += 1
        else:
            document = self._index_call('document_read', lambda: self.index.get(docid))
            self._remember(document)
        self.visited.add(docid)
        return dict(docid=docid, text=document.get('raw_text', document['text']))

    def execute(self, calls):
        from search_comp.evaluation.tool_agent import Registry, ToolError
        from search_comp.data.tool_recovery import RecoverableToolError, validate_official_calls

        try:
            validate_official_calls(calls, self.allow_visit)
        except RecoverableToolError as error:
            raise ToolError(str(error)) from None
        if sum(self.counts.values()) + len(calls) > self.max_calls:
            raise ToolError('local tool-call budget exhausted')
        handlers = {'search': self.search}
        if self.allow_visit:
            handlers['get_document'] = self.get_document
        for call in calls:
            self.counts[call['name']] += 1
        return Registry(handlers).execute(calls)
