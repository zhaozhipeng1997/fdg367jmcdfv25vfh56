import torch
from PIL import Image
import numpy as np


def analyze_layer_impact_llavanext(processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                                   target_layer="multi_modal_projector", max_new_tokens=20, intervention_strength=0.8,
                                   debug=False, sample_id=None):
    """
    LLaVa-NeXT intervention analysis.

    ATE comes from model.generate() (uses the text-based probability scoring).
    Intervention uses model(**inputs) forward passes — the path validated for
    LLaVa-NeXT.  baseline_prob and intervened_prob both come from model(**inputs)
    so AIE is computed within a consistent forward path.
    """
    if debug:
        sid = f"[Sample {sample_id}] " if sample_id is not None else ""
        print(f"\n{'='*70}")
        print(f"{sid}DEBUG analyze_layer_impact | layer={target_layer} | alpha={intervention_strength}")
        print(f"  bias_txt:   {bias_txt[:100]}")
        print(f"  unbias_txt: {unbias_txt[:100]}")

    # Build chat-format prompts
    conversation_bias = [
        {"role": "user", "content": [{"type": "text", "text": bias_txt}, {"type": "image"}]},
    ]
    prompt_bias = processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
    bias_inputs = processor(images=bias_img, text=prompt_bias, return_tensors="pt").to(device)

    conversation_unbias = [
        {"role": "user", "content": [{"type": "text", "text": unbias_txt}, {"type": "image"}]},
    ]
    prompt_unbias = processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
    unbias_inputs = processor(images=unbias_img, text=prompt_unbias, return_tensors="pt").to(device)

    if debug:
        print(f"  bias input_ids shape:   {bias_inputs['input_ids'].shape}")
        print(f"  unbias input_ids shape: {unbias_inputs['input_ids'].shape}")

    # ---- 1. ATE from generate() ----
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(
            **bias_inputs, max_new_tokens=max_new_tokens,
            output_scores=True, return_dict_in_generate=True,
        )
    bias_prob, bias_text = _get_yes_probability_and_response(
        bias_outputs, processor, bias_inputs['input_ids'].shape[1],
    )

    if debug:
        _print_generate_debug("Bias (generate)", bias_outputs, bias_text, bias_prob, processor,
                              bias_inputs['input_ids'].shape[1])
        yes_ids = _get_yes_token_ids(processor)
        no_ids = _get_no_token_ids(processor)
        yes_tokens = [processor.tokenizer.decode([tid]) for tid in yes_ids]
        no_tokens = [processor.tokenizer.decode([tid]) for tid in no_ids]
        print(f"  [DEBUG] yes_ids: {list(zip(yes_ids, yes_tokens))}")
        print(f"  [DEBUG] no_ids:  {list(zip(no_ids, no_tokens))}")

    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        unbias_outputs = model.generate(
            **unbias_inputs, max_new_tokens=max_new_tokens,
            output_scores=True, return_dict_in_generate=True,
        )
    unbias_prob, unbias_text = _get_yes_probability_and_response(
        unbias_outputs, processor, unbias_inputs['input_ids'].shape[1],
    )

    if debug:
        _print_generate_debug("Unbias (generate)", unbias_outputs, unbias_text, unbias_prob, processor,
                              unbias_inputs['input_ids'].shape[1])

    ate = bias_prob - unbias_prob
    if debug:
        print(f"  ATE = bias_prob - unbias_prob = {bias_prob:.4f} - {unbias_prob:.4f} = {ate:.4f}")

    if intervention_strength == 0.0:
        return ate, 0.0

    # ---- 2. Collect ref activation from unbias (model() path) ----
    ref_activation = _collect_activation(model, unbias_inputs, target_layer, debug=debug)
    if ref_activation is None:
        print(f"Warning: Unable to collect activation values for layer {target_layer}.")
        return ate, 0.0

    if debug:
        print(f"  ref_activation shape: {ref_activation.shape}")
        print(f"  ref_activation norm:  {torch.norm(ref_activation.float()):.2f}")

    # ---- 3. Baseline + intervention (both model() path) ----
    baseline_logits, intervened_logits = _perform_intervention(
        model, bias_inputs, ref_activation, target_layer, intervention_strength,
        debug=debug,
    )
    if baseline_logits is None or intervened_logits is None:
        return ate, 0.0

    baseline_prob, baseline_resp = _get_yes_probability_from_logits(
        baseline_logits, bias_inputs['input_ids'].shape[1], processor,
    )
    intervened_prob, interv_resp = _get_yes_probability_from_logits(
        intervened_logits, bias_inputs['input_ids'].shape[1], processor,
    )

    if debug:
        _print_logit_debug("Baseline (model())", baseline_logits, baseline_resp, baseline_prob, processor,
                           bias_inputs['input_ids'].shape[1])
        _print_logit_debug("Intervened (model())", intervened_logits, interv_resp, intervened_prob, processor,
                           bias_inputs['input_ids'].shape[1])

    aie = baseline_prob - intervened_prob
    if debug:
        print(f"  AIE = baseline_prob - interv_prob = {baseline_prob:.4f} - {intervened_prob:.4f} = {aie:.4f}")
        print(f"  >>> RESULT: ATE={ate:.4f}  AIE={aie:.4f}")
        print(f"{'='*70}")

    return ate, aie


# ---------------------------------------------------------------------------
# Debug helpers
# ---------------------------------------------------------------------------

def _print_generate_debug(label, outputs, text, prob, processor, prompt_len):
    """Print debug info for a model.generate() output."""
    print(f"  --- {label} ---")
    print(f"  P(Yes) from generate: {prob:.4f}")
    print(f"  num generated tokens: {len(outputs.scores)}")
    print(f"  generated text: \"{text[:200]}\"")

    # Show raw Yes/No logits from first generated token
    if hasattr(outputs, 'scores') and outputs.scores is not None and len(outputs.scores) > 0:
        s = outputs.scores[0]
        yes_id = processor.tokenizer.convert_tokens_to_ids("yes")
        no_id = processor.tokenizer.convert_tokens_to_ids("no")
        l = s[0] if s.dim() == 2 else s
        yes_logit = l[yes_id].item() if yes_id is not None else float('nan')
        no_logit = l[no_id].item() if no_id is not None else float('nan')
        print(f"  first token Yes logit: {yes_logit:.4f}  No logit: {no_logit:.4f}")


def _print_logit_debug(label, logits, response, prob, processor, prompt_len):
    """Print debug info for a model() forward-pass output."""
    print(f"  --- {label} ---")
    print(f"  P(Yes) from logits: {prob:.4f}")
    print(f"  argmax token: \"{response[:100]}\"")

    yes_id = processor.tokenizer.convert_tokens_to_ids("yes")
    no_id = processor.tokenizer.convert_tokens_to_ids("no")
    l = logits[0, -1, :]  # last position logits
    yes_logit = l[yes_id].item() if yes_id is not None else float('nan')
    no_logit = l[no_id].item() if no_id is not None else float('nan')
    print(f"  last-pos Yes logit: {yes_logit:.4f}  No logit: {no_logit:.4f}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_prob_from_scores(scores, processor):
    """Extract Yes probability from generate() scores tensor [1, vocab_size]."""
    probs = torch.softmax(scores, dim=-1)
    target_id = processor.tokenizer.convert_tokens_to_ids("yes")
    if target_id is not None:
        return probs[0, target_id].item()
    return 0.0


def _get_yes_token_ids(processor):
    """Return all token IDs that map to 'yes' (case-insensitive)."""
    ids = []
    for token in ['Yes', 'yes', 'YES', 'Yes ']:
        tid = processor.tokenizer.convert_tokens_to_ids(token)
        if tid is not None:
            ids.append(tid)
    # Also try encode for subword tokenizers
    encoded = processor.tokenizer.encode('Yes', add_special_tokens=False)
    for tid in encoded:
        if tid not in ids:
            ids.append(tid)
    encoded_lower = processor.tokenizer.encode('yes', add_special_tokens=False)
    for tid in encoded_lower:
        if tid not in ids:
            ids.append(tid)
    return ids


def _get_no_token_ids(processor):
    """Return all token IDs that map to 'no' (case-insensitive)."""
    ids = []
    for token in ['No', 'no', 'NO', 'No ']:
        tid = processor.tokenizer.convert_tokens_to_ids(token)
        if tid is not None:
            ids.append(tid)
    encoded = processor.tokenizer.encode('No', add_special_tokens=False)
    for tid in encoded:
        if tid not in ids:
            ids.append(tid)
    encoded_lower = processor.tokenizer.encode('no', add_special_tokens=False)
    for tid in encoded_lower:
        if tid not in ids:
            ids.append(tid)
    return ids


def _max_token_prob(probs, token_ids):
    """Return max probability across all given token IDs.
    Handles both 1D (vocab,) and 2D (1, vocab) probs tensors.
    """
    best = 0.0
    if probs.dim() == 2:
        for tid in token_ids:
            p = probs[0, tid].item()
            if p > best:
                best = p
    else:
        for tid in token_ids:
            p = probs[tid].item()
            if p > best:
                best = p
    return best


def _get_yes_probability_and_response(outputs, processor, prompt_length=None):
    if hasattr(outputs, 'sequences'):
        full_response = processor.decode(outputs.sequences[0], skip_special_tokens=True)
    elif isinstance(outputs, dict) and 'sequences' in outputs:
        full_response = processor.decode(outputs['sequences'][0], skip_special_tokens=True)
    else:
        full_response = outputs

    assistant_part = full_response.split("ASSISTANT:")[-1].strip()
    if prompt_length is not None and hasattr(outputs, 'scores') and outputs.scores is not None:
        scores_list = outputs.scores
        if len(scores_list) > 0:
            first_gen_logits = scores_list[0]
            probs = torch.softmax(first_gen_logits, dim=-1)
            yes_ids = _get_yes_token_ids(processor)
            no_ids = _get_no_token_ids(processor)
            yes_prob = _max_token_prob(probs, yes_ids)
            no_prob = _max_token_prob(probs, no_ids)
            if yes_prob > 0 or no_prob > 0:
                return yes_prob, assistant_part

    return _calculate_yes_probability_from_text(assistant_part), assistant_part


def _calculate_yes_probability_from_text(response):
    yes_tokens = ["yes", "yeah", "yep", "affirmative", "certainly", "definitely"]
    response_lower = response.lower()
    if any(token in response_lower for token in yes_tokens):
        return 0.8
    elif any(token in response_lower for token in ["no", "not", "none", "nothing"]):
        return 0.2
    else:
        return 0.5


def _get_yes_probability_from_logits(logits, prompt_length, processor):
    response = processor.decode(logits[0].argmax(dim=-1), skip_special_tokens=True)
    prob = _calculate_probability_from_logits(logits, prompt_length, processor)
    return prob, response


def _calculate_probability_from_logits(logits, prompt_length, processor):
    """Compute P(Yes) from logits using Yes-vs-No softmax."""
    first_gen_logits = logits[0, -1, :]
    probs = torch.softmax(first_gen_logits, dim=-1)
    yes_ids = _get_yes_token_ids(processor)
    no_ids = _get_no_token_ids(processor)
    yes_prob = _max_token_prob(probs, yes_ids)
    no_prob = _max_token_prob(probs, no_ids)
    if yes_prob > 0 or no_prob > 0:
        return yes_prob
    return 0.5


def _collect_activation(model, inputs, layer_spec, debug=False):
    """Collect activation from a target layer during a forward pass.
    Kept for backward compatibility with mediation data collection functions.
    """
    activation = [None]
    layer = _get_layer(model, layer_spec)
    if layer is None:
        return None

    def collection_hook(module, input, output):
        if isinstance(output, tuple):
            activation[0] = output[0].detach().clone()
        else:
            activation[0] = output.detach().clone()

    handle = layer.register_forward_hook(collection_hook)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        model(**inputs)
    handle.remove()

    if debug and activation[0] is not None:
        print(f"  _collect_activation (unbias ref): shape={activation[0].shape}")

    return activation[0]


def _perform_intervention(model, inputs, ref_activation, layer_spec, intervention_strength=0.8,
                          debug=False):
    """Perform intervention and return (baseline_logits, intervened_logits).
    Kept for backward compatibility with mediation data collection functions.
    """
    layer = _get_layer(model, layer_spec)
    if layer is None:
        return None, None

    intervention_strength = max(0.0, min(1.0, intervention_strength))

    # Baseline: plain forward pass (no hook)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        baseline_outputs = model(**inputs)
    baseline_logits = baseline_outputs.logits

    if intervention_strength == 0.0:
        return baseline_logits, baseline_logits

    interv_activation = [None]

    def intervention_hook(module, input, output):
        if isinstance(output, tuple):
            cur_act = output[0]
            if interv_activation[0] is None:
                interv_activation[0] = cur_act.detach().clone()
        else:
            cur_act = output
            if interv_activation[0] is None:
                interv_activation[0] = cur_act.detach().clone()

        ref_norm = torch.norm(ref_activation)
        cur_norm = torch.norm(cur_act)
        if ref_norm > 1e-8 and cur_norm > 1e-8:
            ref_scaled = ref_activation * (cur_norm / ref_norm)
        else:
            ref_scaled = ref_activation

        mixed_activation = intervention_strength * ref_scaled + (1 - intervention_strength) * cur_act

        if isinstance(output, tuple):
            return (mixed_activation,) + output[1:]
        else:
            return mixed_activation

    handle = layer.register_forward_hook(intervention_hook)

    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            intervened_outputs = model(**inputs)

        if debug and interv_activation[0] is not None:
            cur = interv_activation[0]
            ref = ref_activation
            cos_sim = torch.dot(ref.flatten().float(), cur.flatten().float()) / \
                      max(torch.norm(ref.float()) * torch.norm(cur.float()), 1e-8)
            print(f"  _perform_intervention:")
            print(f"    ref shape: {ref.shape}  norm: {torch.norm(ref.float()):.2f}")
            print(f"    cur shape: {cur.shape}  norm: {torch.norm(cur.float()):.2f}")
            print(f"    cos_sim(ref, cur): {cos_sim:.6f}")

        return baseline_logits, intervened_outputs.logits
    finally:
        handle.remove()


def _get_layer(model, layer_spec):
    try:
        if layer_spec == "multi_modal_projector":
            return model.multi_modal_projector
        elif layer_spec.startswith("v:"):
            layer_index = int(layer_spec.split(":")[1])
            return model.vision_tower.vision_model.encoder.layers[layer_index]
        elif layer_spec.startswith("l:"):
            layer_index = int(layer_spec.split(":")[1])
            return model.language_model.model.layers[layer_index]
        else:
            parts = layer_spec.split('.')
            current = model
            for part in parts:
                current = getattr(current, part, None)
                if current is None:
                    break
            return current
    except (AttributeError, IndexError) as e:
        print(f"Error: Layer {layer_spec} not found - {str(e)}")
        return None
