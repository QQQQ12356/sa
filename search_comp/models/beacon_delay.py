"""One-completion Beacon delay with isolated raw reads and strict state replay."""

from ..evaluation.beacon_generation import BeaconGenerationState


def delayed_training_groups(regions, shifted_labels, length):
    """Group tool bodies without an intervening supervised assistant segment.

    Regions may be split by document or by tool call. Unsupervised headers
    between bodies do not create an extra assistant turn.
    """
    regions = [(int(start), int(end)) for start, end in regions if end > start]
    starts = []
    previous_end = None
    for start, end in regions:
        if previous_end is None or (shifted_labels[:, previous_end - 1:start - 1] != -100).any():
            starts.append(start)
        previous_end = end
    return list(zip(starts, starts[1:] + [length]))


def forward_delayed(model, regions):
    """Differentiable raw CE, strict Beacon commit and loss-free CE replay.

    CE is collected on the raw branch once. Optional output KL is collected
    on the compressed replay branch, so it can train the compressor directly.
    Continuation/readout losses are collected on compression only. No detach
    or no_grad is used: subsequent turns backpropagate through committed memory.
    """
    if model.beacon_config.beacon_preserve_native_linear_state:
        raise ValueError('delay 训练要求 beacon_preserve_native_linear_state=False')
    memory = model._mem
    plan, length, labels = memory._segments, memory._seq_len, memory._labels
    groups = delayed_training_groups(regions, labels, length)
    if not groups:
        return model._run_beacon_windows()

    def run(start, stop, raw=False):
        current = model._mem
        current._pos, current._seg_idx, current._seq_len = start, 0, stop
        current._segments = ([(start, stop, 'keep')] if raw else
                             [(max(start, left), min(stop, right), mode)
                              for left, right, mode in plan if left < stop and right > start])
        return model._run_beacon_windows()

    run(0, groups[0][0])
    replay_labels = labels.new_full(labels.shape, -100)
    last_logits = None
    for start, stop in groups:
        committed = model._mem
        raw = committed.fork()
        # A branch owns its loss lists; fork keeps tensors attached to autograd.
        for name in ('_readout_losses', '_cont_losses', '_distill_losses'):
            setattr(raw, name, list(getattr(committed, name)))
        raw._teacher_logits = None
        model._mem = raw
        run(start, stop, raw=True)
        # Carry CE totals, but never raw KV, recurrent state or convolution state.
        committed._batch_loss, committed._valid_num = raw._batch_loss, raw._valid_num
        model._mem = committed
        committed._labels = replay_labels
        try:
            last_logits = run(start, stop)
        finally:
            committed._labels = labels
    memory._segments, memory._seq_len = plan, length
    return last_logits


def generate_delayed(model, input_ids, regions, max_new_tokens, do_sample, temperature,
                     top_p, eos_token_ids, stop_texts, tokenizer, reuse_cache,
                     question_input_ids, repetition_penalty, state, presence_penalty):
    """Read new observations raw once, then commit Beacon and replay output.

    The caller tracks newly received regions independently of cache reuse.
    On a cache miss, unchanged older regions are compressed immediately.
    No temporary KV, recurrent state, or convolution state is committed.
    """
    base = state.memory.fork() if reuse_cache and state.memory is not None else None
    immediate_regions = [region for region in regions if tuple(region) not in state.delay_regions]
    temporary = BeaconGenerationState()
    temporary.prepare(dict(input_ids=input_ids[0].tolist(), regions=[]))
    temporary.memory = base.fork() if base is not None else None
    try:
        generated = model._beacon_generate_loop(
            input_ids, immediate_regions, max_new_tokens, do_sample, temperature, top_p,
            eos_token_ids, stop_texts, tokenizer, reuse_cache, question_input_ids,
            repetition_penalty, temporary, presence_penalty,
        )
        # Release raw caches before rebuilding the persistent branch.
        temporary.reset()
        model._mem = base
        state.memory = base
        model.prefill_and_get_cache(
            input_ids, regions, reuse_cache=reuse_cache,
            question_input_ids=question_input_ids, generation_state=state,
        )
        # Match normal generation: the final sampled token is still pending.
        replay = generated[:, :-1]
        if replay.shape[1]:
            model.prefill_and_get_cache(replay, [], reuse_cache=True,
                                        question_input_ids=question_input_ids)
        state.save_generated(model._mem, generated[0].tolist())
        return generated
    except Exception:
        temporary.reset()
        state.reset()
        model._mem = base
        raise
