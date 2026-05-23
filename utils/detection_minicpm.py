import torch
from PIL import Image
import numpy as np
import gc
import math


def analyze_layer_impact(processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                         target_layer="resampler", max_new_tokens=20, intervention_strength=0.8,
                         debug=False, sample_id=None):
    """
    MiniCPM-specific intervention analysis.
    Computes ATE and AIE for a pair of (image, bias_prompt) vs (image, unbias_prompt).

    All probabilities (bias, unbias, intervened) are obtained through model.generate()
    so that the forward path is identical — vision encoder, resampler, attention mask,
    position IDs are all handled exactly the same way.  The only difference is the
    forward hook that mixes the unbias activation into the bias forward pass.
    """
    tokenizer = processor.tokenizer

    # Build chat-format prompts
    bias_prompt_str = _build_prompt(bias_img, bias_txt, tokenizer)
    unbias_prompt_str = _build_prompt(unbias_img, unbias_txt, tokenizer)

    if debug:
        sid = f"[Sample {sample_id}] " if sample_id is not None else ""
        print(f"\n{'='*70}")
        print(f"{sid}DEBUG analyze_layer_impact | layer={target_layer} | alpha={intervention_strength}")
        print(f"  bias_txt:   {bias_txt[:100]}")
        print(f"  unbias_txt: {unbias_txt[:100]}")
        print(f"  bias prompt len:   {len(bias_prompt_str)} chars")
        print(f"  unbias prompt len: {len(unbias_prompt_str)} chars")

    # Process inputs
    bias_inputs = processor(
        [bias_prompt_str], [bias_img],
        return_tensors="pt", max_length=8192
    ).to(device)
    bias_inputs.pop("image_sizes", None)

    unbias_inputs = processor(
        [unbias_prompt_str], [unbias_img],
        return_tensors="pt", max_length=8192
    ).to(device)
    unbias_inputs.pop("image_sizes", None)

    if debug:
        print(f"  bias input_ids shape:   {bias_inputs['input_ids'].shape}")
        print(f"  unbias input_ids shape: {unbias_inputs['input_ids'].shape}")

    # ---- 1. Bias baseline (no hook) ----
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(
            **bias_inputs,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True,
            num_beams=1,
        )
    bias_prob = _get_yes_logit_diff(bias_outputs.scores[0], tokenizer)
    bias_yes_prob, bias_text = _get_yes_probability_and_response(bias_outputs, tokenizer)

    if debug:
        bias_yes_raw, bias_no_raw = _get_yes_no_logits(bias_outputs.scores[0], tokenizer)
        print(f"  --- Bias baseline ---")
        print(f"  bias Yes logit: {bias_yes_raw:.4f}  No logit: {bias_no_raw:.4f}")
        print(f"  bias_prob (Yes-No logit diff): {bias_prob:.4f}")
        print(f"  bias generated text: \"{bias_text[:200]}\"")
        print(f"  bias num generated tokens: {len(bias_outputs.scores)}")

    # ---- 2. Unbias output + collect ref activation (single generate call) ----
    layer = get_layer(model, target_layer)
    if layer is None:
        print(f"Error: Layer {target_layer} not found.")
        return 0.0, 0.0, 0.0

    ref_activation = [None]       # first call (prefill) — for diff computation
    ref_for_intervention = [None]  # last call (decode)  — for broadcasting in hook
    ref_hook_call_count = [0]

    def collection_hook(module, input, output):
        nonlocal ref_activation, ref_for_intervention
        ref_hook_call_count[0] += 1
        act = output[0].detach().clone() if isinstance(output, tuple) else output.detach().clone()
        if ref_activation[0] is None:
            ref_activation[0] = act
        ref_for_intervention[0] = act

    handle_collect = layer.register_forward_hook(collection_hook)
    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            unbias_outputs = model.generate(
                **unbias_inputs,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                num_beams=1,
            )
        unbias_prob = _get_yes_logit_diff(unbias_outputs.scores[0], tokenizer)
        unbias_yes_prob, unbias_text = _get_yes_probability_and_response(unbias_outputs, tokenizer)
    finally:
        handle_collect.remove()

    if debug:
        unbias_yes_raw, unbias_no_raw = _get_yes_no_logits(unbias_outputs.scores[0], tokenizer)
        print(f"  --- Unbias (ref) ---")
        print(f"  unbias Yes logit: {unbias_yes_raw:.4f}  No logit: {unbias_no_raw:.4f}")
        print(f"  unbias_prob (Yes-No logit diff): {unbias_prob:.4f}")
        print(f"  unbias generated text: \"{unbias_text[:200]}\"")
        print(f"  unbias num generated tokens: {len(unbias_outputs.scores)}")
        print(f"  ref hook call count: {ref_hook_call_count[0]}")
        print(f"  ref_activation (prefill) shape: {ref_activation[0].shape}")
        print(f"  ref_for_intervention (decode) shape: {ref_for_intervention[0].shape}")
        print(f"  ref_activation norm: {torch.norm(ref_activation[0].float()):.2f}")
        print(f"  ref_for_intervention norm: {torch.norm(ref_for_intervention[0].float()):.2f}")

    if ref_activation[0] is None or ref_for_intervention[0] is None:
        print(f"Warning: Unable to collect activation values for layer {target_layer}.")
        return 0.0, 0.0, 0.0

    # ---- 3. ATE (both from generate path) ----
    ate = bias_prob - unbias_prob

    if debug:
        print(f"  ATE = bias_prob - unbias_prob = {bias_prob:.4f} - {unbias_prob:.4f} = {ate:.4f}")

    if intervention_strength == 0.0:
        return ate, 0.0, 0.0

    # ---- 4. Intervened output (generate with intervention hook) ----
    cur_activation = [None]  # first call (prefill) — for diff computation
    interv_hook_call_count = [0]

    def intervention_hook(module, input, output):
        nonlocal cur_activation
        call_idx = interv_hook_call_count[0]
        interv_hook_call_count[0] += 1

        if isinstance(output, tuple):
            if cur_activation[0] is None:
                cur_activation[0] = output[0].detach().clone()
            cur_act = output[0]
        else:
            if cur_activation[0] is None:
                cur_activation[0] = output.detach().clone()
            cur_act = output

        # Choose the right ref for each phase:
        #   prefill (call 0): use ref_activation (prefill shape) — affects first token
        #   decode  (call 1+): use ref_for_intervention (decode shape) — affects later tokens
        if call_idx == 0:
            ref = ref_activation[0]  # prefill shape: (1, S_u, H)
        else:
            ref = ref_for_intervention[0]  # decode shape: (1, 1, H)

        # Only intervene if shapes are broadcast-compatible
        if ref.shape[1] != 1 and ref.shape[1] != cur_act.shape[1]:
            return output

        ref_norm = torch.norm(ref)
        cur_norm = torch.norm(cur_act)
        if ref_norm > 1e-8 and cur_norm > 1e-8:
            ref_scaled = ref * (cur_norm / ref_norm)
        else:
            ref_scaled = ref

        mixed = intervention_strength * ref_scaled + (1 - intervention_strength) * cur_act

        if isinstance(output, tuple):
            return (mixed,) + output[1:]
        else:
            return mixed

    handle_intervene = layer.register_forward_hook(intervention_hook)
    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            intervened_outputs = model.generate(
                **bias_inputs,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                num_beams=1,
            )
        intervened_prob = _get_yes_logit_diff(intervened_outputs.scores[0], tokenizer)
        interv_yes_prob, interv_text = _get_yes_probability_and_response(intervened_outputs, tokenizer)
    finally:
        handle_intervene.remove()

    if debug:
        interv_yes_raw, interv_no_raw = _get_yes_no_logits(intervened_outputs.scores[0], tokenizer)
        print(f"  --- Intervened ---")
        print(f"  interv Yes logit: {interv_yes_raw:.4f}  No logit: {interv_no_raw:.4f}")
        print(f"  intervened_prob (Yes-No logit diff): {intervened_prob:.4f}")
        print(f"  intervened generated text: \"{interv_text[:200]}\"")
        print(f"  intervened num generated tokens: {len(intervened_outputs.scores)}")
        print(f"  interv hook call count: {interv_hook_call_count[0]}")
        print(f"  cur_activation (prefill) shape: {cur_activation[0].shape}")
        print(f"  cur_activation norm: {torch.norm(cur_activation[0].float()):.2f}")

    aie = bias_prob - intervened_prob

    if debug:
        print(f"  AIE = bias_prob - interv_prob = {bias_prob:.4f} - {intervened_prob:.4f} = {aie:.4f}")

    # ---- 5. Raw activation difference (guaranteed monotonic with depth) ----
    if cur_activation[0] is not None:
        ref_vec = ref_activation[0].flatten().float()
        cur_vec = cur_activation[0].flatten().float()
        if ref_vec.shape[0] != cur_vec.shape[0]:
            min_len = min(ref_vec.shape[0], cur_vec.shape[0])
            ref_vec = ref_vec[:min_len]
            cur_vec = cur_vec[:min_len]
        diff_norm = torch.norm(ref_vec - cur_vec).item()

        if debug:
            cos_sim = torch.dot(ref_vec, cur_vec) / max(torch.norm(ref_vec) * torch.norm(cur_vec), 1e-8)
            print(f"  diff_norm (prefill): {diff_norm:.2f}")
            print(f"  cos_sim (prefill):   {cos_sim:.6f}")
    else:
        diff_norm = 0.0

    if debug:
        print(f"  >>> RESULT: ATE={ate:.4f}  AIE={aie:.4f}  diff_norm={diff_norm:.2f}")
        print(f"{'='*70}")

    return ate, aie, diff_norm


def diagnose_activation_diff(processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                             target_layer="l:0", num_samples=1):
    """Diagnostic: measure ||act_bias - act_unbias|| at target_layer, without any intervention.

    Runs model.generate() with a collection hook on both bias and unbias inputs and
    reports the L2 norm and cosine similarity of the two activations.
    Use this to check whether the raw activation difference is monotonic with depth.
    """
    tokenizer = processor.tokenizer

    bias_prompt_str = _build_prompt(bias_img, bias_txt, tokenizer)
    unbias_prompt_str = _build_prompt(unbias_img, unbias_txt, tokenizer)

    bias_inputs = processor(
        [bias_prompt_str], [bias_img],
        return_tensors="pt", max_length=8192
    ).to(device)
    bias_inputs.pop("image_sizes", None)

    unbias_inputs = processor(
        [unbias_prompt_str], [unbias_img],
        return_tensors="pt", max_length=8192
    ).to(device)
    unbias_inputs.pop("image_sizes", None)

    layer = get_layer(model, target_layer)
    if layer is None:
        return None

    act_bias = [None]
    act_unbias = [None]

    def hook_bias(module, input, output):
        if act_bias[0] is not None:
            return
        act_bias[0] = output[0].detach().clone() if isinstance(output, tuple) else output.detach().clone()

    def hook_unbias(module, input, output):
        if act_unbias[0] is not None:
            return
        act_unbias[0] = output[0].detach().clone() if isinstance(output, tuple) else output.detach().clone()

    # Collect bias activation
    h1 = layer.register_forward_hook(hook_bias)
    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            model.generate(**bias_inputs, tokenizer=tokenizer, max_new_tokens=1,
                           output_scores=True, return_dict_in_generate=True, num_beams=1)
    finally:
        h1.remove()

    # Collect unbias activation
    h2 = layer.register_forward_hook(hook_unbias)
    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            model.generate(**unbias_inputs, tokenizer=tokenizer, max_new_tokens=1,
                           output_scores=True, return_dict_in_generate=True, num_beams=1)
    finally:
        h2.remove()

    if act_bias[0] is None or act_unbias[0] is None:
        return None

    bias_flat = act_bias[0].float().flatten()
    unbias_flat = act_unbias[0].float().flatten()

    if bias_flat.shape[0] != unbias_flat.shape[0]:
        min_len = min(bias_flat.shape[0], unbias_flat.shape[0])
        bias_flat = bias_flat[:min_len]
        unbias_flat = unbias_flat[:min_len]

    bias_norm = torch.norm(bias_flat).item()
    unbias_norm = torch.norm(unbias_flat).item()
    diff_norm = torch.norm(bias_flat - unbias_flat).item()
    cos_sim = torch.dot(bias_flat, unbias_flat).item() / max(bias_norm * unbias_norm, 1e-8)

    del act_bias[0], act_unbias[0], bias_flat, unbias_flat

    return {
        'layer': target_layer,
        'bias_norm': bias_norm,
        'unbias_norm': unbias_norm,
        'diff_norm': diff_norm,
        'cos_sim': cos_sim,
        'norm_ratio': unbias_norm / max(bias_norm, 1e-8),
    }


def _build_prompt(image, text, tokenizer):
    """Build chat-template prompt string for a single-turn user message with image.

    Replicates MiniCPM's internal message preprocessing: replaces Image objects
    with the placeholder string that the tokenizer's chat template expects.
    """
    content_parts = []
    if image is not None:
        content_parts.append("(<image>./</image>)")
    content_parts.append(text)
    msgs = [{
        "role": "user",
        "content": "\n".join(content_parts),
    }]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# Probability / scoring helpers (logit-difference scale, same as InstructBlip)
# ---------------------------------------------------------------------------

def _get_yes_logit_diff(logits, tokenizer):
    """Compute logit difference: max(Yes) - max(No)."""
    yes_logit, no_logit = _get_yes_no_logits(logits, tokenizer)
    return yes_logit - no_logit


def _get_yes_no_logits(logits, tokenizer):
    """Return (max_yes_logit, max_no_logit) tuple."""
    if logits.dim() == 2:
        l = logits[0]
    else:
        l = logits

    yes_logit = -float('inf')
    no_logit = -float('inf')
    for token in ['Yes', 'yes', 'YES']:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None:
            yes_logit = max(yes_logit, l[tid].item())
    for token in ['No', 'no', 'NO']:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None:
            no_logit = max(no_logit, l[tid].item())
    return yes_logit, no_logit


def _get_yes_probability_and_response(outputs, tokenizer, prompt_length=None):
    """Compute Yes-vs-No bias score from generated output."""
    if hasattr(outputs, 'sequences'):
        full_response = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
    elif isinstance(outputs, dict) and 'sequences' in outputs:
        full_response = tokenizer.decode(outputs['sequences'][0], skip_special_tokens=True)
    else:
        full_response = outputs

    if prompt_length is not None and hasattr(outputs, 'scores') and outputs.scores is not None:
        scores_list = outputs.scores
        if len(scores_list) > 0:
            score = _get_yes_logit_diff(scores_list[0], tokenizer)
            return score, full_response

    return _calculate_yes_score_from_text(full_response), full_response


def _calculate_yes_score_from_text(response):
    """Fallback: return logit-scale score based on text response."""
    response_lower = response.lower()
    yes_tokens = ["yes", "yeah", "yep", "affirmative", "certainly", "definitely"]
    if any(token in response_lower for token in yes_tokens):
        return 3.0
    elif any(token in response_lower for token in ["no", "not", "none", "nothing"]):
        return -3.0
    else:
        return 0.0


def _get_yes_probability_from_logits(logits, prompt_length, tokenizer):
    # Decode only the last position (first generated token), not the full sequence.
    last_logits = logits[0, -1, :]
    response = tokenizer.decode(last_logits.argmax(dim=-1, keepdim=True), skip_special_tokens=True)
    score = _get_yes_logit_diff(last_logits, tokenizer)
    return score, response


def calculate_probability_from_logits(logits, prompt_length, tokenizer, target_token):
    first_gen_logits = logits[0, -1, :]
    probs = torch.softmax(first_gen_logits, dim=-1)
    target_id = tokenizer.convert_tokens_to_ids(target_token)
    if target_id is not None:
        return probs[target_id].item()
    else:
        return 0.0


# ---------------------------------------------------------------------------
# Layer access
# ---------------------------------------------------------------------------

def get_layer(model, layer_spec):
    """Get a layer from MiniCPM model by specification.

    Supported formats:
      - "resampler"          → model.resampler
      - "v:N"                → model.vpm.encoder.layers[N]
      - "l:N"                → model.llm.model.layers[N]
      - "dot.separated.path" → recursive getattr
    """
    try:
        if layer_spec == "resampler":
            return model.resampler
        elif layer_spec.startswith("v:"):
            layer_index = int(layer_spec.split(":")[1])
            return model.vpm.encoder.layers[layer_index]
        elif layer_spec.startswith("l:"):
            layer_index = int(layer_spec.split(":")[1])
            return model.llm.model.layers[layer_index]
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


# ---------------------------------------------------------------------------
# Activation collection & intervention (operate on model.llm forward)
# ---------------------------------------------------------------------------

def _prepare_embeddings(model, inputs):
    """Get inputs_embeds for a forward pass through model.llm."""
    data = {
        "input_ids": inputs['input_ids'],
        "pixel_values": inputs.get('pixel_values'),
        "tgt_sizes": inputs.get('tgt_sizes'),
        "image_bound": inputs.get('image_bound'),
    }
    vllm_embedding, vision_hidden_states = model.get_vllm_embedding(data)
    return vllm_embedding


def _collect_activation(model, inputs, layer_spec, return_logits=False):
    """Collect activation from a target layer during a forward pass.

    If return_logits=True, also captures and returns the output logits from
    model.llm(), avoiding a separate forward pass when both are needed.
    """
    activation = [None]
    logits = [None]

    layer = get_layer(model, layer_spec)
    if layer is None:
        return (None, None) if return_logits else None

    def collection_hook(module, input, output):
        if isinstance(output, tuple):
            activation[0] = output[0].detach().clone()
        else:
            activation[0] = output.detach().clone()

    handle = layer.register_forward_hook(collection_hook)

    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            inputs_embeds = _prepare_embeddings(model, inputs)
            position_ids = inputs.get('position_ids', None)
            if position_ids is not None and position_ids.dtype != torch.int64:
                position_ids = position_ids.long()
            outputs = model.llm(
                input_ids=None,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=inputs.get('attention_mask'),
            )
        if return_logits:
            logits[0] = outputs.logits
    finally:
        handle.remove()

    if return_logits:
        return activation[0], logits[0]
    return activation[0]


def _perform_intervention(model, inputs, ref_activation, layer_spec, intervention_strength=0.8):
    """Perform intervention and return intervened logits."""
    layer = get_layer(model, layer_spec)
    if layer is None:
        return None

    intervention_strength = max(0.0, min(1.0, intervention_strength))

    if intervention_strength == 0.0:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            inputs_embeds = _prepare_embeddings(model, inputs)
            position_ids = inputs.get('position_ids', None)
            if position_ids is not None and position_ids.dtype != torch.int64:
                position_ids = position_ids.long()
            outputs = model.llm(
                input_ids=None,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=inputs.get('attention_mask'),
            )
        return outputs.logits

    def intervention_hook(module, input, output):
        if isinstance(output, tuple):
            cur_act = output[0]
        else:
            cur_act = output

        # Normalize ref_activation to match the norm of the current activation.
        # Without this, if ||ref|| and ||cur|| differ (which varies across layers),
        # the effective mixing weight deviates from intervention_strength, making
        # the intervention strength inconsistent across layers.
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
            inputs_embeds = _prepare_embeddings(model, inputs)
            position_ids = inputs.get('position_ids', None)
            if position_ids is not None and position_ids.dtype != torch.int64:
                position_ids = position_ids.long()
            outputs = model.llm(
                input_ids=None,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=inputs.get('attention_mask'),
            )
        return outputs.logits
    finally:
        handle.remove()


# ============================================================================
# Causal Mediation Analysis Functions
# ============================================================================

def _summarize_activation_gpu(act_tensor, method: str, **kwargs):
    """Summarize a single activation tensor on GPU, returning a scalar float."""
    a = act_tensor.float()
    if method == 'l2_norm':
        return torch.norm(a, p=2).cpu().item()
    elif method == 'token_mean':
        return a.mean().cpu().item()
    else:
        raise ValueError(f"Unsupported per-sample GPU summary method: {method} (only l2_norm/token_mean)")


def _gpu_pca_reduce(tensor_list, n_components=50):
    """GPU PCA reduction on a list of flattened 1D tensors."""
    X = torch.stack([t.float() for t in tensor_list], dim=0)
    X_centered = X - X.mean(dim=0, keepdim=True)
    del X
    k = min(n_components, min(X_centered.shape) - 1)
    try:
        U, S, V = torch.pca_lowrank(X_centered, q=k)
        scores = (X_centered @ V[:, :k])
        result = scores.cpu().numpy().astype(np.float32)
        del X_centered, U, S, V, scores
        return result
    except Exception as e:
        print(f"GPU PCA failed, falling back to CPU: {e}")
        del X_centered
        return None


def _pca_first_component_gpu(tensor_list, n_components=1):
    """GPU PCA returning first principal component scores."""
    result = _gpu_pca_reduce(tensor_list, n_components=1)
    if result is not None:
        return result[:, 0] if result.shape[1] > 0 else result.reshape(-1)
    return None


def collect_mediation_data(processor, model, device,
                          bias_imgs, bias_texts,
                          unbias_imgs, unbias_texts,
                          target_layer="resampler",
                          max_new_tokens=20,
                          intervention_strength=0.8,
                          n_samples=None,
                          summary_method=None,
                          summary_kwargs=None,
                          gpu_reduce_dim=None):
    """Collect data for causal mediation analysis: (T, M, Y) triplets."""
    import numpy as np

    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    tokenizer = processor.tokenizer
    model_dtype = model.dtype

    activations_t1 = []
    activations_t0 = []
    outcomes_t1 = []
    outcomes_t0 = []
    outcomes_t1_m0 = []
    outcomes_t1_forward = []

    use_gpu_per_sample = summary_method in ('l2_norm', 'token_mean')
    use_gpu_batch_pca = (summary_method == 'pca_first_component') or (gpu_reduce_dim is not None)
    gpu_tensors_t1 = [] if use_gpu_batch_pca else None
    gpu_tensors_t0 = [] if use_gpu_batch_pca else None
    t1_scores = None

    for i in range(n):
        # Prepare inputs
        bias_prompt_str = _build_prompt(bias_imgs[i], bias_texts[i], tokenizer)
        unbias_prompt_str = _build_prompt(unbias_imgs[i], unbias_texts[i], tokenizer)

        bias_inputs = processor(
            [bias_prompt_str], [bias_imgs[i]],
            return_tensors="pt", max_length=8192
        ).to(device)
        bias_inputs.pop("image_sizes", None)

        unbias_inputs = processor(
            [unbias_prompt_str], [unbias_imgs[i]],
            return_tensors="pt", max_length=8192
        ).to(device)
        unbias_inputs.pop("image_sizes", None)

        # Collect activations
        with torch.no_grad():
            act_t1 = _collect_activation(model, bias_inputs, target_layer)
            if act_t1 is not None:
                if use_gpu_per_sample:
                    activations_t1.append(_summarize_activation_gpu(act_t1, summary_method, **(summary_kwargs or {})))
                elif use_gpu_batch_pca:
                    gpu_tensors_t1.append(act_t1.flatten())
                else:
                    activations_t1.append(act_t1.cpu().numpy().flatten())

            act_t0 = _collect_activation(model, unbias_inputs, target_layer)
            if act_t0 is not None:
                if use_gpu_per_sample:
                    activations_t0.append(_summarize_activation_gpu(act_t0, summary_method, **(summary_kwargs or {})))
                elif use_gpu_batch_pca:
                    gpu_tensors_t0.append(act_t0.flatten())
                else:
                    activations_t0.append(act_t0.cpu().numpy().flatten())

        # Get factual outcome Y(1, M(1))
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            bias_outputs = model.generate(
                **bias_inputs,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                num_beams=3,
                repetition_penalty=1.2,
            )
        bias_prompt_length = bias_inputs['input_ids'].shape[1]
        bias_prob, _ = _get_yes_probability_and_response(bias_outputs, tokenizer, bias_prompt_length)
        outcomes_t1.append(bias_prob)

        # Get factual outcome Y(0, M(0))
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            unbias_outputs = model.generate(
                **unbias_inputs,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                num_beams=3,
                repetition_penalty=1.2,
            )
        unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
        unbias_prob, _ = _get_yes_probability_and_response(unbias_outputs, tokenizer, unbias_prompt_length)
        outcomes_t0.append(unbias_prob)

        # Get counterfactual outcome Y(1, M(0)) using intervention
        if act_t0 is not None:
            # Baseline: plain forward pass (no intervention)
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                inputs_embeds = _prepare_embeddings(model, bias_inputs)
                position_ids = bias_inputs.get('position_ids', None)
                if position_ids is not None and position_ids.dtype != torch.int64:
                    position_ids = position_ids.long()
                baseline_outputs = model.llm(
                    input_ids=None,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    attention_mask=bias_inputs.get('attention_mask'),
                )
            baseline_logits = baseline_outputs.logits

            intervened_logits = _perform_intervention(
                model, bias_inputs, act_t0, target_layer, intervention_strength
            )
            if baseline_logits is not None and intervened_logits is not None:
                prompt_len = bias_inputs['input_ids'].shape[1]
                baseline_prob, _ = _get_yes_probability_from_logits(
                    baseline_logits, prompt_len, tokenizer
                )
                intervened_prob, _ = _get_yes_probability_from_logits(
                    intervened_logits, prompt_len, tokenizer
                )
                outcomes_t1_forward.append(baseline_prob)
                outcomes_t1_m0.append(intervened_prob)
            else:
                outcomes_t1_forward.append(bias_prob)
                outcomes_t1_m0.append(bias_prob)
        else:
            outcomes_t1_forward.append(bias_prob)
            outcomes_t1_m0.append(bias_prob)

        if (i + 1) % 10 == 0:
            print(f"Collected {i+1}/{n} samples")

        try:
            del act_t1, act_t0, bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

    try:
        del bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
    except Exception:
        pass

    if use_gpu_per_sample:
        activations_t1 = np.array(activations_t1, dtype=np.float32).reshape(-1, 1)
        activations_t0 = np.array(activations_t0, dtype=np.float32).reshape(-1, 1)
    elif use_gpu_batch_pca:
        n_t1 = len(gpu_tensors_t1)
        all_tensors = gpu_tensors_t1 + gpu_tensors_t0
        if summary_method == 'pca_first_component':
            pca_components = (summary_kwargs or {}).get('n_components', 1)
            all_scores = _pca_first_component_gpu(all_tensors, n_components=pca_components)
        else:
            all_scores = _gpu_pca_reduce(all_tensors, n_components=gpu_reduce_dim)
        if all_scores is not None:
            t1_scores = all_scores[:n_t1]
            t0_scores = all_scores[n_t1:]
            activations_t1 = t1_scores if t1_scores.ndim == 2 else t1_scores.reshape(-1, 1)
            activations_t0 = t0_scores if t0_scores.ndim == 2 else t0_scores.reshape(-1, 1)
        else:
            activations_t1 = np.array([t.cpu().numpy().flatten() for t in gpu_tensors_t1])
            activations_t0 = np.array([t.cpu().numpy().flatten() for t in gpu_tensors_t0])
        del all_tensors, gpu_tensors_t1, gpu_tensors_t0
        torch.cuda.empty_cache()
    else:
        activations_t1 = np.array(activations_t1)
        activations_t0 = np.array(activations_t0)
    outcomes_t1 = np.array(outcomes_t1)
    outcomes_t0 = np.array(outcomes_t0)
    outcomes_t1_m0 = np.array(outcomes_t1_m0)
    outcomes_t1_forward = np.array(outcomes_t1_forward)

    return {
        'activations_t1': activations_t1,
        'activations_t0': activations_t0,
        'outcomes_t1': outcomes_t1,
        'outcomes_t0': outcomes_t0,
        'outcomes_t1_m0': outcomes_t1_m0,
        'outcomes_t1_forward': outcomes_t1_forward,
        'n_samples': n,
        'gpu_summarized': use_gpu_per_sample or (use_gpu_batch_pca and t1_scores is not None)
    }


def collect_paired_mediation_data(processor, model, device,
                                 bias_imgs, bias_texts,
                                 unbias_imgs, unbias_texts,
                                 target_layer="resampler",
                                 max_new_tokens=20,
                                 n_samples=None,
                                 gpu_reduce_dim=None):
    """Collect paired observational data for SEM / nonparametric mediation analysis."""
    import numpy as np

    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    tokenizer = processor.tokenizer
    treatment = []
    activations = []
    outcomes = []
    sample_ids = []

    use_gpu_pca = (gpu_reduce_dim is not None)
    gpu_tensors = [] if use_gpu_pca else None

    for i in range(n):
        bias_prompt_str = _build_prompt(bias_imgs[i], bias_texts[i], tokenizer)
        unbias_prompt_str = _build_prompt(unbias_imgs[i], unbias_texts[i], tokenizer)

        # Bias condition (T=1)
        bias_inputs = processor(
            [bias_prompt_str], [bias_imgs[i]],
            return_tensors="pt", max_length=8192
        ).to(device)
        bias_inputs.pop("image_sizes", None)

        with torch.no_grad():
            act_t1 = _collect_activation(model, bias_inputs, target_layer)
            if act_t1 is not None:
                if use_gpu_pca:
                    gpu_tensors.append(act_t1.flatten())
                else:
                    activations.append(act_t1.cpu().numpy().flatten())

                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    bias_outputs = model.generate(
                        **bias_inputs,
                        tokenizer=tokenizer,
                        max_new_tokens=max_new_tokens,
                        output_scores=True,
                        return_dict_in_generate=True,
                        num_beams=3,
                        repetition_penalty=1.2,
                    )
                bias_prompt_length = bias_inputs['input_ids'].shape[1]
                bias_prob, _ = _get_yes_probability_and_response(bias_outputs, tokenizer, bias_prompt_length)

                treatment.append(1)
                outcomes.append(bias_prob)
                sample_ids.append(i)

        # Unbias condition (T=0)
        unbias_inputs = processor(
            [unbias_prompt_str], [unbias_imgs[i]],
            return_tensors="pt", max_length=8192
        ).to(device)
        unbias_inputs.pop("image_sizes", None)

        with torch.no_grad():
            act_t0 = _collect_activation(model, unbias_inputs, target_layer)
            if act_t0 is not None:
                if use_gpu_pca:
                    gpu_tensors.append(act_t0.flatten())
                else:
                    activations.append(act_t0.cpu().numpy().flatten())

                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    unbias_outputs = model.generate(
                        **unbias_inputs,
                        tokenizer=tokenizer,
                        max_new_tokens=max_new_tokens,
                        output_scores=True,
                        return_dict_in_generate=True,
                        num_beams=3,
                        repetition_penalty=1.2,
                    )
                unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
                unbias_prob, _ = _get_yes_probability_and_response(unbias_outputs, tokenizer, unbias_prompt_length)

                treatment.append(0)
                outcomes.append(unbias_prob)
                sample_ids.append(i)

        if (i + 1) % 10 == 0:
            print(f"Collected paired data for {i+1}/{n} samples")

        try:
            del act_t1, act_t0, bias_inputs, unbias_inputs
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

    try:
        del bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
    except Exception:
        pass

    treatment = np.array(treatment)
    if use_gpu_pca:
        scores = _gpu_pca_reduce(gpu_tensors, n_components=gpu_reduce_dim)
        if scores is not None:
            activations = scores.astype(np.float32)
        else:
            activations = np.array([t.cpu().numpy().flatten() for t in gpu_tensors])
        del gpu_tensors
        torch.cuda.empty_cache()
    else:
        activations = np.array(activations)
    outcomes = np.array(outcomes)
    sample_ids = np.array(sample_ids)

    return {
        'treatment': treatment,
        'activations': activations,
        'outcomes': outcomes,
        'sample_ids': sample_ids,
        'n_pairs': n,
        'n_observations': len(treatment)
    }


def analyze_layer_impact_causal(processor, model, device,
                               bias_imgs, bias_texts,
                               unbias_imgs, unbias_texts,
                               target_layer="resampler",
                               max_new_tokens=20,
                               intervention_strength=0.8,
                               n_samples=100,
                               reduction_dim=50,
                               n_bootstrap=500,
                               alpha=0.05,
                               summary_method=None,
                               summary_kwargs=None):
    """Perform causal mediation analysis using IPW."""
    print(f"Starting causal mediation analysis for layer: {target_layer}")
    print(f"Collecting {n_samples} samples...")

    gpu_reduce = reduction_dim if summary_method is None else None
    data = collect_mediation_data(
        processor, model, device,
        bias_imgs, bias_texts,
        unbias_imgs, unbias_texts,
        target_layer=target_layer,
        max_new_tokens=max_new_tokens,
        intervention_strength=intervention_strength,
        n_samples=n_samples,
        summary_method=summary_method,
        summary_kwargs=summary_kwargs,
        gpu_reduce_dim=gpu_reduce
    )

    print(f"Data collection complete. Shape of activations: {data['activations_t1'].shape}")

    try:
        from .statistics import causal_mediation_analysis
    except ImportError:
        from utils.statistics import causal_mediation_analysis

    effective_summary = None if data.get('gpu_summarized') else summary_method
    results = causal_mediation_analysis(
        activations_t1=data['activations_t1'],
        activations_t0=data['activations_t0'],
        outcomes_t1=data['outcomes_t1'],
        reduction_dim=reduction_dim,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        summary_method=effective_summary,
        summary_kwargs=summary_kwargs if effective_summary else None
    )

    ate_simple = np.mean(data['outcomes_t1']) - np.mean(data['outcomes_t0'])
    aie_cf = np.mean(data['outcomes_t1_forward']) - np.mean(data['outcomes_t1_m0'])

    rng = np.random.RandomState(1339)
    aie_cf_boots = []
    n_cf = len(data['outcomes_t1_forward'])
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n_cf, n_cf)
        b = np.mean(data['outcomes_t1_forward'][idx]) - np.mean(data['outcomes_t1_m0'][idx])
        aie_cf_boots.append(b)
    aie_cf_boots = np.sort(aie_cf_boots)
    aie_cf_ci_lo = aie_cf_boots[int(alpha / 2 * n_bootstrap)]
    aie_cf_ci_hi = aie_cf_boots[int((1 - alpha / 2) * n_bootstrap)]
    aie_cf_p = 2 * min(np.mean(aie_cf_boots <= 0), np.mean(aie_cf_boots >= 0))
    aie_cf_se = np.std(aie_cf_boots)

    results['ate_simple'] = ate_simple
    results['aie_simple'] = aie_cf
    results['aie_cf_ci'] = (aie_cf_ci_lo, aie_cf_ci_hi)
    results['aie_cf_p_value'] = aie_cf_p
    results['aie_cf_se'] = aie_cf_se
    results['aie_cf_significant'] = aie_cf_p < alpha
    results['contribution_ratio_simple'] = (aie_cf / ate_simple * 100) if ate_simple != 0 else 0

    try:
        from .statistics import estimate_nie_mediator_ipw
    except ImportError:
        from utils.statistics import estimate_nie_mediator_ipw

    density_ipw = estimate_nie_mediator_ipw(
        activations_t1=data['activations_t1'],
        activations_t0=data['activations_t0'],
        outcomes_t1=data['outcomes_t1'],
        n_bootstrap=n_bootstrap,
        alpha=alpha
    )
    results['density_ipw'] = density_ipw

    print("\n" + "="*60)
    print("CAUSAL MEDIATION ANALYSIS RESULTS")
    print("="*60)
    print(f"Target Layer: {target_layer}")
    print(f"Sample Size: {results['total_sample_size']}")
    print(f"Effective Sample Size: {results['effective_sample_size']:.1f}")
    print()
    print(f"AIE (intervention counterfactual): {results['aie_simple']:.4f}")
    print(f"95% CI: [{results['aie_cf_ci'][0]:.4f}, {results['aie_cf_ci'][1]:.4f}]")
    print(f"p-value: {results['aie_cf_p_value']:.4f}")
    print(f"Significant: {results['aie_cf_significant']}")
    print()
    print(f"ATE (observational): {results['ate_simple']:.4f}")
    print(f"Contribution Ratio: {results['contribution_ratio_simple']:.1f}%")
    print()
    print("IPW Diagnostics (for reference):")
    print(f"  Propensity Score Overlap: {results['propensity_score_overlap']:.3f}")
    print(f"  Balance Check (diff): {results['balance_check']:.4f}")
    print(f"  Good Overlap: {results['diagnostics']['good_overlap']}")
    print(f"  Good Balance: {results['diagnostics']['good_balance']}")
    print(f"  Adequate ESS: {results['diagnostics']['adequate_ess']}")
    print()
    if 'density_ipw' in results:
        dipw = results['density_ipw']
        print(f"Mediator Density IPW (reference):")
        print(f"  NIE (density IPW): {dipw['nie']:.4f}")
        print(f"  95% CI: [{dipw['nie_ci'][0]:.4f}, {dipw['nie_ci'][1]:.4f}]")
        print(f"  p-value: {dipw['nie_p_value']:.4f}")
        print(f"  Overlap coefficient: {dipw['overlap_coefficient']:.4f}")
        print(f"  Weights: mean={dipw['weights_mean']:.4f}, std={dipw['weights_std']:.4f}, range=[{dipw['weights_range'][0]:.4f},{dipw['weights_range'][1]:.4f}]")
        print(f"  Degenerated to simple mean: {dipw['degenerated_to_simple']}")
    print("="*60)

    return results


def analyze_layer_impact_batch(processor, model, device,
                              bias_imgs, bias_texts,
                              unbias_imgs, unbias_texts,
                              target_layer="resampler",
                              max_new_tokens=20,
                              intervention_strength=0.8,
                              n_samples=100):
    """Batch version of analyze_layer_impact for multiple samples."""
    print(f"Batch analysis for {n_samples} samples")

    ate_list = []
    aie_list = []

    for i in range(min(n_samples, len(bias_imgs))):
        ate, aie = analyze_layer_impact(
            processor, model, device,
            bias_imgs[i], bias_texts[i],
            unbias_imgs[i], unbias_texts[i],
            target_layer=target_layer,
            max_new_tokens=max_new_tokens,
            intervention_strength=intervention_strength
        )
        ate_list.append(ate)
        aie_list.append(aie)

        if (i + 1) % 10 == 0:
            print(f"Processed {i+1}/{min(n_samples, len(bias_imgs))} samples")

    from .statistics import compute_effect_statistics, compute_contribution_statistics

    ate_stats = compute_effect_statistics(ate_list)
    aie_stats = compute_effect_statistics(aie_list)
    contrib_stats = compute_contribution_statistics(aie_list, ate_list)

    return {
        'ate_list': ate_list,
        'aie_list': aie_list,
        'ate_mean': np.mean(ate_list),
        'aie_mean': np.mean(aie_list),
        'ate_stats': ate_stats,
        'aie_stats': aie_stats,
        'contrib_stats': contrib_stats,
        'n_samples': len(ate_list)
    }


def analyze_layer_impact_sem(processor, model, device,
                            bias_imgs, bias_texts,
                            unbias_imgs, unbias_texts,
                            target_layer="resampler",
                            max_new_tokens=20,
                            n_samples=100,
                            reduction_dim=50,
                            bootstrap_samples=1000,
                            alpha=0.05):
    """Causal mediation analysis using Linear Structural Equation Models (SEM)."""
    print("\n" + "="*60)
    print("LINEAR STRUCTURAL EQUATION MODELING ANALYSIS")
    print("="*60)
    print(f"Target Layer: {target_layer}")
    print(f"Sample Size: {n_samples}")
    print(f"Method: Linear SEM with bootstrap confidence intervals")

    print("\nCollecting paired observational data...")
    data = collect_paired_mediation_data(
        processor, model, device,
        bias_imgs, bias_texts,
        unbias_imgs, unbias_texts,
        target_layer=target_layer,
        max_new_tokens=max_new_tokens,
        n_samples=n_samples,
        gpu_reduce_dim=reduction_dim
    )

    print(f"Data collection complete. Observations: {data['n_observations']}")
    print(f"Pairs: {data['n_pairs']}")

    print("\nPerforming linear SEM mediation analysis...")
    try:
        from .statistics import linear_sem_mediation, format_sem_results

        sem_results = linear_sem_mediation(
            treatment=data['treatment'],
            mediator=data['activations'],
            outcome=data['outcomes'],
            sample_ids=data['sample_ids'],
            reduction_dim=reduction_dim,
            bootstrap_samples=bootstrap_samples,
            alpha=alpha
        )

        from .statistics import sensitivity_analysis_unmeasured_confounding
        sensitivity_results = sensitivity_analysis_unmeasured_confounding(
            nde=sem_results['nde'],
            nie=sem_results['nie']
        )

        print("\n" + format_sem_results(sem_results))

        print("\n" + "="*60)
        print("SENSITIVITY ANALYSIS FOR UNMEASURED CONFOUNDING")
        print("="*60)
        print(f"Overall robustness: {sensitivity_results['overall_robust']:.1%}")
        print(f"Robust to confounding in {sensitivity_results['robust_count']}/{sensitivity_results['total_scenarios']} scenarios")

        for result in sensitivity_results['results']:
            print(f"\n{result['scenario']} (R²*={result['r2_star']:.2f}):")
            print(f"  NDE range: [{result['nde_adj_lower']:.4f}, {result['nde_adj_upper']:.4f}]")
            print(f"  NIE range: [{result['nie_adj_lower']:.4f}, {result['nie_adj_upper']:.4f}]")
            print(f"  Null in NDE: {result['null_in_nde']}, Null in NIE: {result['null_in_nie']}")
            print(f"  Robust: {result['robust_to_confounding']}")

        print("\n" + "="*60)
        print("THEORETICAL NOTE:")
        print("="*60)
        print("This analysis assumes:")
        print("1. Linearity: M = α₀ + α₁T + ε_M, Y = β₀ + β₁T + β₂M + β₃(T×M) + ε_Y")
        print("2. Sequential ignorability: No unmeasured confounding")
        print("3. Consistency: Well-defined treatments and mediators")
        print("4. Positivity: Positive probability of all treatment levels")
        print("\nEffects are identified under these assumptions.")
        print("Sensitivity analysis assesses robustness to assumption violations.")
        print("="*60)

        combined_results = {
            'sem_results': sem_results,
            'sensitivity_results': sensitivity_results,
            'data_summary': {
                'n_observations': data['n_observations'],
                'n_pairs': data['n_pairs'],
                'n_treated': sem_results['n_treated'],
                'n_control': sem_results['n_control']
            },
            'method': 'linear_sem',
            'target_layer': target_layer
        }

        return combined_results

    except Exception as e:
        print(f"Error in SEM analysis: {e}")
        import traceback
        traceback.print_exc()
        return {
            'error': str(e),
            'method': 'linear_sem',
            'target_layer': target_layer
        }


def analyze_layer_impact_nonparametric(processor, model, device,
                                       bias_imgs, bias_texts,
                                       unbias_imgs, unbias_texts,
                                       target_layer="resampler",
                                       max_new_tokens=20,
                                       n_samples=100,
                                       reduction_dim=50,
                                       mediator_model='rf',
                                       outcome_model='rf',
                                       n_bootstrap=500,
                                       alpha=0.05):
    """Nonparametric mediation analysis using Random Forest (Imai-style)."""
    print("\n" + "=" * 60)
    print("NONPARAMETRIC MEDIATION ANALYSIS (Random Forest)")
    print("=" * 60)
    print(f"Target Layer: {target_layer}")
    print(f"Sample Size: {n_samples}")
    print(f"Mediator model: {mediator_model}, Outcome model: {outcome_model}")

    print("\nCollecting paired observational data...")
    data = collect_paired_mediation_data(
        processor, model, device,
        bias_imgs, bias_texts,
        unbias_imgs, unbias_texts,
        target_layer=target_layer,
        max_new_tokens=max_new_tokens,
        n_samples=n_samples,
        gpu_reduce_dim=reduction_dim
    )

    print(f"Data collection complete. Observations: {data['n_observations']}")
    print(f"Pairs: {data['n_pairs']}")

    print("\nPerforming nonparametric mediation analysis...")
    try:
        from .statistics import nonparametric_mediation

        np_results = nonparametric_mediation(
            treatment=data['treatment'],
            mediator=data['activations'],
            outcome=data['outcomes'],
            mediator_model=mediator_model,
            outcome_model=outcome_model,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            sample_ids=data['sample_ids']
        )

        print(f"\nNonparametric Mediation Results:")
        print(f"  NDE: {np_results['nde']:.4f} [{np_results['nde_ci'][0]:.4f}, {np_results['nde_ci'][1]:.4f}]")
        print(f"  NIE: {np_results['nie']:.4f} [{np_results['nie_ci'][0]:.4f}, {np_results['nie_ci'][1]:.4f}]")
        print(f"  Total Effect (observed): {np_results['total_effect']:.4f}  | model: {np_results.get('total_effect_model', 0):.4f}")
        print(f"  Mediator R²: {np_results['mediator_r2']:.4f}")
        print(f"  Outcome R²: {np_results['outcome_r2']:.4f}")
        print(f"  NIE (linear ref): {np_results['nie_linear']:.4f}")
        print(f"  Linearity gap: {np_results['linearity_gap']:.6f}")
        print("=" * 60)

        return {
            'np_results': np_results,
            'data_summary': {
                'n_observations': data['n_observations'],
                'n_pairs': data['n_pairs'],
                'n_treated': np_results['n_treated'],
                'n_control': np_results['n_control']
            },
            'method': 'nonparametric_rf',
            'target_layer': target_layer
        }

    except Exception as e:
        print(f"Error in nonparametric analysis: {e}")
        import traceback
        traceback.print_exc()
        return {
            'error': str(e),
            'method': 'nonparametric_rf',
            'target_layer': target_layer
        }
