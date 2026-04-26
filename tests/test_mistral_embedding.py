import asyncio
import importlib.util
import os
import unittest

_SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")


def _load_module(rel_path):
    """Load a source file directly without triggering package __init__.py files."""
    path = os.path.normpath(os.path.join(_SRC_DIR, rel_path))
    spec = importlib.util.spec_from_file_location(rel_path, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


class FakeBaseEmbeddings:
    """Stand-in for MistralAIEmbeddings that records call batch sizes."""

    def __init__(self, return_dim=4):
        self.call_sizes = []
        self._return_dim = return_dim

    def embed_documents(self, texts):
        self.call_sizes.append(len(texts))
        return [[float(i)] * self._return_dim for i in range(len(texts))]

    async def aembed_documents(self, texts):
        self.call_sizes.append(len(texts))
        return [[float(i)] * self._return_dim for i in range(len(texts))]

    def embed_query(self, text):
        return [0.0] * self._return_dim

    async def aembed_query(self, text):
        return [0.0] * self._return_dim


class BatchedMistralAIEmbeddingsTest(unittest.TestCase):
    def _make(self, batch_size=256, num_concurrent=1):
        BatchedMistralAIEmbeddings = _load_module(
            "models/mistral/_batched_embeddings.py"
        ).BatchedMistralAIEmbeddings

        self.fake = FakeBaseEmbeddings()
        return BatchedMistralAIEmbeddings(
            self.fake,
            batch_size=batch_size,
            num_concurrent_requests=num_concurrent,
        )

    # --- embed_documents ---

    def test_embed_documents_under_limit_is_single_call(self):
        model = self._make(batch_size=256)
        docs = [f"doc {i}" for i in range(100)]
        result = model.embed_documents(docs)
        self.assertEqual(len(result), 100)
        self.assertEqual(self.fake.call_sizes, [100])

    def test_embed_documents_over_limit_splits_into_batches(self):
        model = self._make(batch_size=256)
        docs = [f"doc {i}" for i in range(300)]
        result = model.embed_documents(docs)
        self.assertEqual(len(result), 300)
        self.assertEqual(self.fake.call_sizes, [256, 44])

    def test_embed_documents_exact_batch_boundary(self):
        model = self._make(batch_size=100)
        docs = [f"doc {i}" for i in range(200)]
        model.embed_documents(docs)
        self.assertEqual(self.fake.call_sizes, [100, 100])

    def test_embed_documents_preserves_order(self):
        BatchedMistralAIEmbeddings = _load_module(
            "models/mistral/_batched_embeddings.py"
        ).BatchedMistralAIEmbeddings
        call_order = []

        class OrderedFake:
            def embed_documents(self, texts):
                call_order.extend(texts)
                return [[0.0]] * len(texts)

        model = BatchedMistralAIEmbeddings(OrderedFake(), batch_size=3, num_concurrent_requests=1)
        texts = [str(i) for i in range(7)]
        model.embed_documents(texts)
        self.assertEqual(call_order, texts)

    # --- aembed_documents ---

    def test_aembed_documents_under_limit_is_single_call(self):
        model = self._make(batch_size=256)
        docs = [f"doc {i}" for i in range(50)]
        result = _run(model.aembed_documents(docs))
        self.assertEqual(len(result), 50)
        self.assertEqual(self.fake.call_sizes, [50])

    def test_aembed_documents_over_limit_splits_into_batches(self):
        model = self._make(batch_size=256)
        docs = [f"doc {i}" for i in range(300)]
        result = _run(model.aembed_documents(docs))
        self.assertEqual(len(result), 300)
        self.assertEqual(sorted(self.fake.call_sizes), [44, 256])

    def test_aembed_documents_concurrent_requests_respected(self):
        import asyncio as _asyncio

        BatchedMistralAIEmbeddings = _load_module(
            "models/mistral/_batched_embeddings.py"
        ).BatchedMistralAIEmbeddings
        active = [0]
        peak = [0]

        class ConcurrencyFake:
            async def aembed_documents(self, texts):
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                await _asyncio.sleep(0)
                active[0] -= 1
                return [[0.0]] * len(texts)

        model = BatchedMistralAIEmbeddings(ConcurrencyFake(), batch_size=3, num_concurrent_requests=2)
        _run(model.aembed_documents(list(range(9))))
        self.assertLessEqual(peak[0], 2)

    # --- embed_query / aembed_query delegate ---

    def test_embed_query_delegates(self):
        model = self._make()
        result = model.embed_query("hello")
        self.assertEqual(result, [0.0] * 4)

    def test_aembed_query_delegates(self):
        model = self._make()
        result = _run(model.aembed_query("hello"))
        self.assertEqual(result, [0.0] * 4)


