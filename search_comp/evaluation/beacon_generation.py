"""Validated, per-question checkpoints for incremental Beacon generation."""


class BeaconGenerationState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.checkpoints = []
        self.memory = None
        self.input_ids = []
        self.regions = []
        self.cached_input_tokens = 0
        self.delay_regions = []

    def prepare(self, encoded):
        """Consume the longest matching checkpoint; never split a compressed region."""
        ids = list(encoded['input_ids'])
        regions = [tuple(region) for region in encoded['regions']]
        old_ids, old_regions = self.input_ids, self.regions
        new_regions = [region for region in regions
                       if region not in old_regions or ids[:region[1]] != old_ids[:region[1]]]
        self.memory = None
        self.cached_input_tokens = 0
        for prefix, old_regions, memory in reversed(self.checkpoints):
            length = len(prefix)
            if (length < len(ids) and ids[:length] == prefix
                    and not any(start < length < end for start, end in regions)
                    and [region for region in regions if region[1] <= length] == old_regions):
                self.memory = memory
                self.cached_input_tokens = length
                break
        self.checkpoints = []
        self.input_ids, self.regions = ids, regions
        offset = self.cached_input_tokens
        self.delay_regions = [(start - offset, end - offset)
                              for start, end in new_regions if end > offset]
        return dict(input_ids=ids[offset:],
                    regions=[(start - offset, end - offset)
                             for start, end in regions if end > offset])

    def save_prompt(self, memory, local_length):
        """Keep a stable tool boundary even when assistant serialization changes."""
        length = self.cached_input_tokens + local_length
        regions = [region for region in self.regions if region[1] <= length]
        self.checkpoints = [(self.input_ids[:length], regions, memory.fork())]
        self.memory = None

    def save_generated(self, memory, generated):
        # The final sampled token has not been forwarded. Hybrid recurrent
        # state cannot be cropped, so record exactly the tokens actually read.
        for _, _, checkpoint in self.checkpoints:
            checkpoint.share_full_attention_prefix(memory)
        self.checkpoints.append((self.input_ids + generated[:-1], self.regions, memory))
