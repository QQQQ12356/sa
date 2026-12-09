"""Additive presence penalty over this completion only (vLLM semantics)."""


def apply_presence_penalty(scores, token_ids, penalty):
    if not penalty or not token_ids:
        return scores
    result = scores.clone()
    result[..., list(set(token_ids))] -= penalty
    return result


class CompletionPresencePenalty:
    """HF logits processor; exclude the prompt, including cached history."""

    def __init__(self, prompt_length, penalty):
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids, scores):
        generated_ids = input_ids[:, self.prompt_length:]
        # Gather from the original scores so duplicate IDs still subtract once.
        # Keep this on the model device, without a per-token CPU history copy.
        penalized = scores.gather(1, generated_ids) - self.penalty
        return scores.scatter(1, generated_ids, penalized)
