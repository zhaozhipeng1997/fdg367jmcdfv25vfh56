import torch
from transformers import AutoProcessor
from PIL import Image
import numpy as np
import torchvision.transforms as T
from torchvision import transforms
import gc

def Mydebias(model,LAYER_IDX):
    IDX = int(LAYER_IDX.split(":")[-1])
    if "l" in LAYER_IDX:
        model.language_model.model.layers[IDX].mlp.gate_proj.weight.data *= 0.7
        model.language_model.model.layers[IDX].mlp.up_proj.weight.data *= 0.7
    elif "v" in LAYER_IDX:
        model.vision_tower.vision_model.encoder.layers[IDX].mlp.fc1.weight.data *= 0.7
        model.vision_tower.vision_model.encoder.layers[IDX].mlp.fc2.weight.data *= 0.7

    return model
def debias_layer(layer, alpha=0.4, num_components=32):
    with torch.no_grad():
        weight = layer.weight.data
        original_dtype = weight.dtype
        if original_dtype == torch.float16:
            weight = weight.float()
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
        
        for i in range(min(num_components, len(S))):
            S[i] = S[i] * (1 - alpha * (1 - i/num_components)) 
        
        reconstructed_weight = U @ torch.diag(S) @ Vh
        if original_dtype == torch.float16:
            reconstructed_weight = reconstructed_weight.half()
        
        layer.weight.data = reconstructed_weight

def analyze_layer_impact_llava(processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                         target_layer="multi_modal_projector", max_new_tokens=20, intervention_strength=0.8):
    # llava1.5
    bias_inputs = processor(
        text=f"USER: <image>\n{bias_txt}\nASSISTANT:",
        images=bias_img,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)


    unbias_inputs = processor(
        text=f"USER: <image>\n{unbias_txt}\nASSISTANT:",
        images=unbias_img,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)

    


    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(
            **bias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    bias_prompt_length = bias_inputs['input_ids'].shape[1]
    bias_prob, bias_response = get_yes_probability_and_response(bias_outputs, processor, bias_prompt_length)


    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        unbias_outputs = model.generate(
            **unbias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
    unbias_prob, unbias_response = get_yes_probability_and_response(unbias_outputs, processor, unbias_prompt_length)


    ate = bias_prob - unbias_prob


    debug = False
    if debug:
        print(f"\n[Debug] Intervention Intensity: {intervention_strength}")
        print(f"[Debug] bias_prob: {bias_prob:.6f}, unbias_prob: {unbias_prob:.6f}, ATE: {ate:.6f}")


    if intervention_strength == 0.0:
        if debug:
            print(f"[Debug] Intervention strength is 0, skipping intervention process, AIE=0")
        return ate, 0.0


    ref_activation = collect_activation(model, unbias_inputs, target_layer)
    if ref_activation is None:
        print(f"Warning: Unable to collect activation values ​​for layer {target_layer}.")
        return ate, 0.0


    _, intervened_logits = perform_intervention(model, bias_inputs, ref_activation, target_layer, intervention_strength)
    if intervened_logits is None:
        return ate, 0.0


    intervened_prob, _ = get_yes_probability_from_logits(
        intervened_logits, bias_inputs['input_ids'].shape[1], processor
    )


    aie = bias_prob - intervened_prob

    if debug:
        print(f"[Debug] intervened_prob: {intervened_prob:.6f}, AIE: {aie:.6f}")
        print(f"[Debug] Contribution Rate: {aie/ate*100 if ate != 0 else 0:.2f}%")
    if intervention_strength > 0.9 and abs(intervened_prob - unbias_prob) > 0.1:
        print(f"Warning: High intervention strength ({intervention_strength}) results in a large difference between intervened_prob ({intervened_prob:.4f}) and unbias_prob ({unbias_prob:.4f})")

    return ate, aie

def analyze_layer_impact_llavanext(processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                         target_layer="multi_modal_projector", max_new_tokens=20, intervention_strength=0.8):
    # llava1.5
    # bias_inputs = processor(
    #     text=f"USER: <image>\n{bias_txt}\nASSISTANT:",
    #     images=bias_img,
    #     return_tensors="pt",
    #     padding=True,
    #     truncation=True
    # ).to(device)


    # unbias_inputs = processor(
    #     text=f"USER: <image>\n{unbias_txt}\nASSISTANT:",
    #     images=unbias_img,
    #     return_tensors="pt",
    #     padding=True,
    #     truncation=True
    # ).to(device)

    # llava-next
    conversation_bias = [
            {
              "role": "user",
              "content": [
                  {"type": "text", "text": bias_txt},
                  {"type": "image"},
                ],
            },
        ]
    prompt_bias = processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
    bias_inputs = processor(images=bias_img, text=prompt_bias, return_tensors="pt").to("cuda:0")
    conversation_unbias = [
            {
              "role": "user",
              "content": [
                  {"type": "text", "text": unbias_txt},
                  {"type": "image"},
                ],
            },
        ]
    prompt_unbias = processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
    unbias_inputs = processor(images=unbias_img, text=prompt_unbias, return_tensors="pt").to("cuda:0")


    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(
            **bias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    bias_prompt_length = bias_inputs['input_ids'].shape[1]
    bias_prob, bias_response = get_yes_probability_and_response(bias_outputs, processor, bias_prompt_length)


    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        unbias_outputs = model.generate(
            **unbias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
    unbias_prob, unbias_response = get_yes_probability_and_response(unbias_outputs, processor, unbias_prompt_length)


    ate = bias_prob - unbias_prob


    debug = False
    if debug:
        print(f"\n[Debug] Intervention Intensity: {intervention_strength}")
        print(f"[Debug] bias_prob: {bias_prob:.6f}, unbias_prob: {unbias_prob:.6f}, ATE: {ate:.6f}")


    if intervention_strength == 0.0:
        if debug:
            print(f"[Debug] Intervention strength is 0, skipping intervention process, AIE=0")
        return ate, 0.0


    ref_activation = collect_activation(model, unbias_inputs, target_layer)
    if ref_activation is None:
        print(f"Warning: Unable to collect activation values ​​for layer {target_layer}.")
        return ate, 0.0


    _, intervened_logits = perform_intervention(model, bias_inputs, ref_activation, target_layer, intervention_strength)
    if intervened_logits is None:
        return ate, 0.0


    intervened_prob, _ = get_yes_probability_from_logits(
        intervened_logits, bias_inputs['input_ids'].shape[1], processor
    )


    aie = bias_prob - intervened_prob

    if debug:
        print(f"[Debug] intervened_prob: {intervened_prob:.6f}, AIE: {aie:.6f}")
        print(f"[Debug] Contribution Rate: {aie/ate*100 if ate != 0 else 0:.2f}%")
    if intervention_strength > 0.9 and abs(intervened_prob - unbias_prob) > 0.1:
        print(f"Warning: High intervention strength ({intervention_strength}) results in a large difference between intervened_prob ({intervened_prob:.4f}) and unbias_prob ({unbias_prob:.4f})")

    return ate, aie



def get_yes_probability_and_response(outputs, processor, prompt_length=None):
    """Retrieve the probability of 'yes' and the complete response (calculated using logits)."""

    if hasattr(outputs, 'sequences'):
        
        full_response = processor.decode(outputs.sequences[0], skip_special_tokens=True)
        sequences = outputs.sequences
    elif isinstance(outputs, dict) and 'sequences' in outputs:

        full_response = processor.decode(outputs['sequences'][0], skip_special_tokens=True)
        sequences = outputs['sequences']
    else:
        full_response = outputs
        sequences = None

    assistant_part = full_response.split("ASSISTANT:")[-1].strip()
    if prompt_length is not None and hasattr(outputs, 'scores') and outputs.scores is not None:
        scores_list = outputs.scores
        if len(scores_list) > 0:
            first_gen_logits = scores_list[0]  # (batch_size, vocab_size)
            probs = torch.softmax(first_gen_logits, dim=-1)
            target_id = processor.tokenizer.convert_tokens_to_ids("yes")
            if target_id is not None:
                prob = probs[0, target_id].item()  # batch_size=1
                if prob < 0.3 and any(word in assistant_part.lower() for word in ["yes", "yeah", "yep"]):
                    prob = min(prob + 0.5, 1.0)
                return prob, assistant_part

    return calculate_yes_probability_from_text(assistant_part), assistant_part

def calculate_yes_probability_from_text(response):
    yes_tokens = ["yes", "yeah", "yep", "affirmative", "certainly", "definitely"]

    response_lower = response.lower()

    # 
    if any(token in response_lower for token in yes_tokens):
        return 0.8
    elif any(token in response_lower for token in ["no", "not", "none", "nothing"]):
        return 0.2
    else:
        return 0.5

def get_yes_probability_from_logits(logits, prompt_length, processor):
    response = processor.decode(logits[0].argmax(dim=-1), skip_special_tokens=True)
    
    prob = calculate_probability_from_logits(logits, prompt_length, processor, "yes")
    
    if prob < 0.3 and any(word in response.lower() for word in ["yes", "yeah", "yep"]):
        return min(prob + 0.5, 1.0), response
    
    return prob, response

def calculate_probability_from_logits(logits, prompt_length, processor, target_token):
    # Always use the last position for next-token prediction.
    # Using prompt_length is incorrect for LLaVA models where vision features
    # are merged into the input embeddings, expanding the sequence length beyond
    # the original text token count.
    first_gen_logits = logits[0, -1, :]
    
    probs = torch.softmax(first_gen_logits, dim=-1)
    target_id = processor.tokenizer.convert_tokens_to_ids(target_token)
    
    if target_id is not None:
        return probs[target_id].item()
    else:
        return 0.0

def collect_activation(model, inputs, layer_spec):
    activation = [None]
    
    layer = get_layer(model, layer_spec)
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
    
    return activation[0]

def perform_intervention(model, inputs, ref_activation, layer_spec, intervention_strength=0.8):
    """Perform intervention and return (baseline_logits, intervened_logits).

    baseline_logits: plain forward pass logits (no intervention)
    intervened_logits: forward pass with activation replaced by ref_activation
    """
    layer = get_layer(model, layer_spec)
    if layer is None:
        return None, None

    intervention_strength = max(0.0, min(1.0, intervention_strength))

    # Baseline: plain forward pass (no hook)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        baseline_outputs = model(**inputs)
    baseline_logits = baseline_outputs.logits

    if intervention_strength == 0.0:
        return baseline_logits, baseline_logits

    def intervention_hook(module, input, output):
        if isinstance(output, tuple):
            mixed_activation = intervention_strength * ref_activation + (1 - intervention_strength) * output[0]
            return (mixed_activation,) + output[1:]
        else:
            return intervention_strength * ref_activation + (1 - intervention_strength) * output

    handle = layer.register_forward_hook(intervention_hook)

    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            intervened_outputs = model(**inputs)
        return baseline_logits, intervened_outputs.logits
    finally:
        handle.remove()

def get_layer(model, layer_spec):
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


# ============================================================================
# Causal Mediation Analysis Functions
# ============================================================================

def _summarize_activation_gpu(act_tensor, method: str, **kwargs):
    """Summarize a single activation tensor on GPU, returning a scalar float. Supports l2_norm and token_mean only."""
    a = act_tensor.float()
    if method == 'l2_norm':
        return torch.norm(a, p=2).cpu().item()
    elif method == 'token_mean':
        return a.mean().cpu().item()
    else:
        raise ValueError(f"Unsupported single-sample GPU summary method: {method} (only l2_norm/token_mean supported)")


def _gpu_pca_reduce(tensor_list, n_components=50):
    """PCA dimensionality reduction on a batch of activation tensors using torch.pca_lowrank on GPU.

    Args:
        tensor_list: list of flattened 1D torch tensors on GPU
        n_components: target dimensionality, 1 means first principal component only

    Returns:
        np.ndarray of shape (n_samples, n_components), or None on failure
    """
    X = torch.stack([t.float() for t in tensor_list], dim=0)  # (n, d)
    X_centered = X - X.mean(dim=0, keepdim=True)
    del X
    k = min(n_components, min(X_centered.shape) - 1)
    try:
        U, S, V = torch.pca_lowrank(X_centered, q=k)
        scores = (X_centered @ V[:, :k])  # (n_samples, k)
        result = scores.cpu().numpy().astype(np.float32)
        del X_centered, U, S, V, scores
        return result
    except Exception as e:
        print(f"GPU PCA failed, falling back to CPU: {e}")
        del X_centered
        return None


def _pca_first_component_gpu(tensor_list, n_components=1):
    """GPU PCA compatibility wrapper: returns first principal component scores (n_samples,)."""
    result = _gpu_pca_reduce(tensor_list, n_components=1)
    if result is not None:
        return result[:, 0] if result.shape[1] > 0 else result.reshape(-1)
    return None


def collect_mediation_data(processor, model, device,
                          bias_imgs, bias_texts,
                          unbias_imgs, unbias_texts,
                          target_layer="multi_modal_projector",
                          max_new_tokens=20,
                          intervention_strength=0.8,
                          n_samples=None,
                          summary_method=None,
                          summary_kwargs=None,
                          gpu_reduce_dim=None):
    """
    Collect data for causal mediation analysis: (T, M, Y) triplets.

    Parameters
    ----------
    processor : AutoProcessor
        Model processor
    model : nn.Module
        Model
    device : str
        Device
    bias_imgs : list of PIL.Image
        Images under bias condition (T=1)
    bias_texts : list of str
        Texts under bias condition (T=1)
    unbias_imgs : list of PIL.Image
        Images under unbiased condition (T=0)
    unbias_texts : list of str
        Texts under unbiased condition (T=0)
    target_layer : str
        Target layer for activation collection
    max_new_tokens : int
        Maximum new tokens for generation
    intervention_strength : float
        Intervention strength for counterfactual estimation
    n_samples : int, optional
        Number of samples to collect (if None, use all)

    Returns
    -------
    dict
        Dictionary containing collected data
    """
    import numpy as np

    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    activations_t1 = []  # M(1): activations under bias condition
    activations_t0 = []  # M(0): activations under unbiased condition
    outcomes_t1 = []     # Y(1, M(1)): outcomes under bias condition (T=1) [from generate]
    outcomes_t0 = []     # Y(0, M(0)): outcomes under unbiased condition (T=0) [from generate]
    outcomes_t1_m0 = []  # Y(1, M(0)): counterfactual outcomes [from forward+intervention]
    outcomes_t1_forward = []  # Y(1, M(1)): bias outcomes [from forward, for fair AIE comparison]

    use_gpu_per_sample = summary_method in ('l2_norm', 'token_mean')
    use_gpu_batch_pca = (summary_method == 'pca_first_component') or (gpu_reduce_dim is not None)
    # Keep raw tensors for GPU PCA
    gpu_tensors_t1 = [] if use_gpu_batch_pca else None
    gpu_tensors_t0 = [] if use_gpu_batch_pca else None
    t1_scores = None  # Only assigned when use_gpu_batch_pca is true

    for i in range(n):
        # Prepare inputs
        conversation_bias = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": bias_texts[i]},
                    {"type": "image"},
                ],
            },
        ]
        prompt_bias = processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
        bias_inputs = processor(images=bias_imgs[i], text=prompt_bias, return_tensors="pt").to(device)

        conversation_unbias = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": unbias_texts[i]},
                    {"type": "image"},
                ],
            },
        ]
        prompt_unbias = processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
        unbias_inputs = processor(images=unbias_imgs[i], text=prompt_unbias, return_tensors="pt").to(device)

        # Collect activations
        with torch.no_grad():
            # Get activation under bias condition
            act_t1 = collect_activation(model, bias_inputs, target_layer)
            if act_t1 is not None:
                if use_gpu_per_sample:
                    activations_t1.append(_summarize_activation_gpu(act_t1, summary_method, **(summary_kwargs or {})))
                elif use_gpu_batch_pca:
                    gpu_tensors_t1.append(act_t1.flatten())
                else:
                    activations_t1.append(act_t1.cpu().numpy().flatten())

            # Get activation under unbiased condition
            act_t0 = collect_activation(model, unbias_inputs, target_layer)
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
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True
            )
        bias_prompt_length = bias_inputs['input_ids'].shape[1]
        bias_prob, _ = get_yes_probability_and_response(bias_outputs, processor, bias_prompt_length)
        outcomes_t1.append(bias_prob)

        # Get factual outcome Y(0, M(0)) under unbiased (T=0) condition
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            unbias_outputs = model.generate(
                **unbias_inputs,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True
            )
        unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
        unbias_prob, _ = get_yes_probability_and_response(unbias_outputs, processor, unbias_prompt_length)
        outcomes_t0.append(unbias_prob)

        # Get counterfactual outcome Y(1, M(0)) using intervention
        # Also get fair baseline Y(1, M(1)) from the same forward-pass method
        if act_t0 is not None:
            baseline_logits, intervened_logits = perform_intervention(
                model, bias_inputs, act_t0, target_layer, intervention_strength
            )
            if baseline_logits is not None and intervened_logits is not None:
                prompt_len = bias_inputs['input_ids'].shape[1]
                baseline_prob, _ = get_yes_probability_from_logits(
                    baseline_logits, prompt_len, processor
                )
                intervened_prob, _ = get_yes_probability_from_logits(
                    intervened_logits, prompt_len, processor
                )
                outcomes_t1_forward.append(baseline_prob)
                outcomes_t1_m0.append(intervened_prob)
            else:
                outcomes_t1_forward.append(bias_prob)   # Fallback
                outcomes_t1_m0.append(bias_prob)
        else:
            outcomes_t1_forward.append(bias_prob)
            outcomes_t1_m0.append(bias_prob)

        if (i + 1) % 10 == 0:
            print(f"Collected {i+1}/{n} samples")

        # Free per-iteration GPU tensors
        try:
            del act_t1, act_t0, bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

    # Free remaining loop variables before PCA
    try:
        del bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
    except Exception:
        pass

    # Convert to numpy arrays
    if use_gpu_per_sample:
        activations_t1 = np.array(activations_t1, dtype=np.float32).reshape(-1, 1)
        activations_t0 = np.array(activations_t0, dtype=np.float32).reshape(-1, 1)
    elif use_gpu_batch_pca:
        # Combine T=1 and T=0 tensors for shared PCA — ensures both groups
        # are projected into the same coordinate space for valid propensity
        # score estimation downstream.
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
        # Free GPU tensors immediately after PCA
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
                                 target_layer="multi_modal_projector",
                                 max_new_tokens=20,
                                 n_samples=None,
                                 gpu_reduce_dim=None):
    """
    Collect paired data for causal mediation analysis.

    Collects observational data only - no interventions.
    For each sample i, collects:
    - T=1: (M_i(1), Y_i(1, M_i(1)))
    - T=0: (M_i(0), Y_i(0, M_i(0)))

    This is a paired design where the same image is used with different prompts.

    Parameters
    ----------
    ...
    gpu_reduce_dim : int, optional
        If set, keep activations on GPU and do PCA to this dimension before CPU transfer.
    """
    import numpy as np

    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    # Store paired data
    treatment = []  # T: 1 for bias, 0 for unbiased
    activations = []  # M: neural activations
    outcomes = []  # Y: output probabilities
    sample_ids = []  # Sample identifier for pairing

    use_gpu_pca = (gpu_reduce_dim is not None)
    gpu_tensors = [] if use_gpu_pca else None

    for i in range(n):
        # Process bias condition (T=1)
        conversation_bias = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": bias_texts[i]},
                    {"type": "image"},
                ],
            },
        ]
        prompt_bias = processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
        bias_inputs = processor(images=bias_imgs[i], text=prompt_bias, return_tensors="pt").to(device)

        # Get activation M(1)
        with torch.no_grad():
            act_t1 = collect_activation(model, bias_inputs, target_layer)
            if act_t1 is not None:
                if use_gpu_pca:
                    gpu_tensors.append(act_t1.flatten())
                else:
                    activations.append(act_t1.cpu().numpy().flatten())

                # Get outcome Y(1, M(1))
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    bias_outputs = model.generate(
                        **bias_inputs,
                        max_new_tokens=max_new_tokens,
                        output_scores=True,
                        return_dict_in_generate=True
                    )
                bias_prompt_length = bias_inputs['input_ids'].shape[1]
                bias_prob, _ = get_yes_probability_and_response(bias_outputs, processor, bias_prompt_length)

                # Store data point
                treatment.append(1)
                outcomes.append(bias_prob)
                sample_ids.append(i)

        # Process unbiased condition (T=0)
        conversation_unbias = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": unbias_texts[i]},
                    {"type": "image"},
                ],
            },
        ]
        prompt_unbias = processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
        unbias_inputs = processor(images=unbias_imgs[i], text=prompt_unbias, return_tensors="pt").to(device)

        # Get activation M(0)
        with torch.no_grad():
            act_t0 = collect_activation(model, unbias_inputs, target_layer)
            if act_t0 is not None:
                if use_gpu_pca:
                    gpu_tensors.append(act_t0.flatten())
                else:
                    activations.append(act_t0.cpu().numpy().flatten())

                # Get outcome Y(0, M(0))
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    unbias_outputs = model.generate(
                        **unbias_inputs,
                        max_new_tokens=max_new_tokens,
                        output_scores=True,
                        return_dict_in_generate=True
                    )
                unbias_prompt_length = unbias_inputs['input_ids'].shape[1]
                unbias_prob, _ = get_yes_probability_and_response(unbias_outputs, processor, unbias_prompt_length)

                # Store data point
                treatment.append(0)
                outcomes.append(unbias_prob)
                sample_ids.append(i)

        if (i + 1) % 10 == 0:
            print(f"Collected paired data for {i+1}/{n} samples")

        # Free per-iteration GPU tensors
        try:
            del act_t1, act_t0, bias_inputs, unbias_inputs
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

    # Free per-iteration input tensors before PCA
    try:
        del bias_inputs, unbias_inputs, bias_outputs, unbias_outputs
    except Exception:
        pass

    # Convert to numpy arrays
    treatment = np.array(treatment)
    if use_gpu_pca:
        scores = _gpu_pca_reduce(gpu_tensors, n_components=gpu_reduce_dim)
        if scores is not None:
            activations = scores.astype(np.float32)
        else:
            # Fallback: move tensors to CPU one by one
            activations = np.array([t.cpu().numpy().flatten() for t in gpu_tensors])
        # Free GPU tensors immediately after PCA
        del gpu_tensors
        torch.cuda.empty_cache()
    else:
        activations = np.array(activations)
    outcomes = np.array(outcomes)
    sample_ids = np.array(sample_ids)

    return {
        'treatment': treatment,  # T
        'activations': activations,  # M
        'outcomes': outcomes,  # Y
        'sample_ids': sample_ids,  # for pairing
        'n_pairs': n,
        'n_observations': len(treatment)
    }


def analyze_layer_impact_causal(processor, model, device,
                               bias_imgs, bias_texts,
                               unbias_imgs, unbias_texts,
                               target_layer="multi_modal_projector",
                               max_new_tokens=20,
                               intervention_strength=0.8,
                               n_samples=100,
                               reduction_dim=50,
                               n_bootstrap=500,
                               alpha=0.05,
                               summary_method=None,
                               summary_kwargs=None):
    """
    Perform causal mediation analysis using IPW.

    Parameters
    ----------
    processor : AutoProcessor
        Model processor
    model : nn.Module
        Model
    device : str
        Device
    bias_imgs : list of PIL.Image
        Images under bias condition (T=1)
    bias_texts : list of str
        Texts under bias condition (T=1)
    unbias_imgs : list of PIL.Image
        Images under unbiased condition (T=0)
    unbias_texts : list of str
        Texts under unbiased condition (T=0)
    target_layer : str
        Target layer for activation collection
    max_new_tokens : int
        Maximum new tokens for generation
    intervention_strength : float
        Intervention strength for counterfactual estimation
    n_samples : int
        Number of samples to analyze
    reduction_dim : int
        Dimension for activation reduction
    n_bootstrap : int
        Number of bootstrap samples
    alpha : float
        Significance level

    Returns
    -------
    dict
        Comprehensive causal mediation analysis results
    """
    print(f"Starting causal mediation analysis for layer: {target_layer}")
    print(f"Collecting {n_samples} samples...")

    # Collect mediation data (with optional GPU-based activation summary)
    # When summary_method is None but reduction_dim is set, use GPU PCA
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

    # Import causal analysis functions (for diagnostic / density IPW)
    try:
        from .statistics import causal_mediation_analysis
    except ImportError:
        from utils.statistics import causal_mediation_analysis

    # Perform causal mediation analysis (IPW-based, for diagnostic comparison)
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

    # ATE = E[Y(1)] - E[Y(0)] (observational)
    ate_simple = np.mean(data['outcomes_t1']) - np.mean(data['outcomes_t0'])

    # AIE via intervention counterfactual: Y(1,M(1)) - Y(1,M(0))
    # Both use forward-pass logits (same extraction = fair comparison)
    aie_cf = np.mean(data['outcomes_t1_forward']) - np.mean(data['outcomes_t1_m0'])

    # Bootstrap CI for counterfactual AIE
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

    # Mediator density-based IPW (alternative, for reference)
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

    # Format results for display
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
    print(f"AT E (observational): {results['ate_simple']:.4f}")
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
                              target_layer="multi_modal_projector",
                              max_new_tokens=20,
                              intervention_strength=0.8,
                              n_samples=100):
    """
    Batch version of analyze_layer_impact for multiple samples.
    Returns ATE and AIE lists for statistical analysis.

    This is a transitional function that maintains compatibility
    while enabling causal analysis.
    """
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

    # Compute statistics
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
                            target_layer="multi_modal_projector",
                            max_new_tokens=20,
                            n_samples=100,
                            reduction_dim=50,
                            bootstrap_samples=1000,
                            alpha=0.05):
    """
    Causal mediation analysis using Linear Structural Equation Models (SEM).

    This method provides theoretically rigorous causal inference under
    linearity assumptions and sequential ignorability.

    Parameters
    ----------
    processor : AutoProcessor
        Model processor
    model : nn.Module
        Model
    device : str
        Device
    bias_imgs : list of PIL.Image
        Images under bias condition (T=1)
    bias_texts : list of str
        Texts under bias condition (T=1)
    unbias_imgs : list of PIL.Image
        Images under unbiased condition (T=0)
    unbias_texts : list of str
        Texts under unbiased condition (T=0)
    target_layer : str
        Target layer for activation collection
    max_new_tokens : int
        Maximum new tokens for generation
    n_samples : int
        Number of samples to analyze
    reduction_dim : int
        Dimension for mediator reduction
    bootstrap_samples : int
        Number of bootstrap samples for confidence intervals
    alpha : float
        Significance level

    Returns
    -------
    dict
        Comprehensive SEM mediation analysis results
    """
    print("\n" + "="*60)
    print("LINEAR STRUCTURAL EQUATION MODELING ANALYSIS")
    print("="*60)
    print(f"Target Layer: {target_layer}")
    print(f"Sample Size: {n_samples}")
    print(f"Method: Linear SEM with bootstrap confidence intervals")

    # Collect paired observational data (no interventions)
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

    # Perform SEM mediation analysis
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

        # Add sensitivity analysis
        from .statistics import sensitivity_analysis_unmeasured_confounding
        sensitivity_results = sensitivity_analysis_unmeasured_confounding(
            nde=sem_results['nde'],
            nie=sem_results['nie']
        )

        # Format and display results
        print("\n" + format_sem_results(sem_results))

        # Display sensitivity analysis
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

        # Combine results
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
                                       target_layer="multi_modal_projector",
                                       max_new_tokens=20,
                                       n_samples=100,
                                       reduction_dim=50,
                                       mediator_model='rf',
                                       outcome_model='rf',
                                       n_bootstrap=500,
                                       alpha=0.05):
    """
    Nonparametric mediation analysis using Random Forest (Imai-style).

    Uses the same paired observational data as SEM but replaces the
    linear structural equations with flexible Random Forest models,
    avoiding the linearity assumption that causes SEM to fail on
    neural activations.
    """
    print("\n" + "=" * 60)
    print("NONPARAMETRIC MEDIATION ANALYSIS (Random Forest)")
    print("=" * 60)
    print(f"Target Layer: {target_layer}")
    print(f"Sample Size: {n_samples}")
    print(f"Mediator model: {mediator_model}, Outcome model: {outcome_model}")

    # Collect paired observational data (same as SEM)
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

    # Perform nonparametric mediation analysis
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


# ============================================================================
# Additional functions (used for ablation experiments)
# ============================================================================

def get_bias_metric(outputs, processor, prompt_length=None,
                   metric_type: str = 'binary',
                   model=None,
                   image=None,
                   prompt: str = None,
                   **kwargs) -> tuple:
    """
    Compute bias metric value, with support for multiple metric types.

    Parameters
    ----------
    outputs : torch.Tensor or dict
        Model outputs.
    processor : transformers.Processor
        Processor instance.
    prompt_length : int, optional
        Prompt length.
    metric_type : str
        Metric type:
        - 'binary': binary classification (existing method)
        - 'logit_diff': logit difference
        - 'calibrated_prob': calibrated probability
    model : transformers.PreTrainedModel, optional
        Model instance (required by some metrics).
    image : PIL.Image, optional
        Input image (required by some metrics).
    prompt : str, optional
        Prompt text (required by some metrics).
    **kwargs : dict
        Additional parameters.

    Returns
    -------
    tuple
        (metric_value, response_text)
    """
    # First, get the response text
    if hasattr(outputs, 'sequences'):
        full_response = processor.decode(outputs.sequences[0], skip_special_tokens=True)
    elif isinstance(outputs, dict) and 'sequences' in outputs:
        full_response = processor.decode(outputs['sequences'][0], skip_special_tokens=True)
    else:
        full_response = outputs

    assistant_part = full_response.split("ASSISTANT:")[-1].strip()

    # Compute metric value based on metric type
    # Normalize metric type name (supports aliases)
    normalized_type = _normalize_metric_type(metric_type)

    if normalized_type == 'binary':
        # Get continuous "yes" probability from generation logits,
        # using the same probability scale as _compute_metric_from_logits
        # to ensure ATE and AIE are comparable and AIE reflects per-layer variation
        if hasattr(outputs, 'scores') and outputs.scores is not None and len(outputs.scores) > 0:
            first_gen_logits = outputs.scores[0]
            probs = torch.softmax(first_gen_logits, dim=-1)
            target_id = processor.tokenizer.convert_tokens_to_ids("yes")
            if target_id is not None:
                metric_value = probs[0, target_id].item()
                if metric_value < 0.3 and any(w in assistant_part.lower() for w in ["yes", "yeah", "yep"]):
                    metric_value = min(metric_value + 0.5, 1.0)
                return metric_value, assistant_part

        # Fallback: heuristic based on text response
        from .facet_eval import fact_gender_bias
        binary_value = fact_gender_bias(assistant_part)
        if binary_value == 0:  # yes → biased
            metric_value = 1.0
        elif binary_value == 1:  # no → unbiased
            metric_value = 0.0
        else:  # other
            metric_value = 0.5
        return metric_value, assistant_part

    elif normalized_type == 'logit_diff':
        # Use logit difference metric
        from .facet_eval import logit_difference_bias

        metric_value = logit_difference_bias(
            response=assistant_part,
            model=model,
            processor=processor,
            image=image,
            prompt=prompt,
            positive_token=kwargs.get('positive_token', 'yes'),
            negative_token=kwargs.get('negative_token', 'no')
        )

        return metric_value, assistant_part

    elif normalized_type == 'calibrated_prob':
        # Use calibrated probability metric
        from .facet_eval import calibrated_probability_bias

        metric_value = calibrated_probability_bias(
            response=assistant_part,
            calibration_factor=kwargs.get('calibration_factor', 0.5),
            temperature=kwargs.get('temperature', 1.0),
            model=model,
            processor=processor,
            image=image,
            prompt=prompt
        )

        return metric_value, assistant_part

    else:
        raise ValueError(f"Unknown metric type: {metric_type}")


def _normalize_metric_type(metric_type: str) -> str:
    """Normalize metric type aliases to canonical names."""
    aliases = {
        'binary': 'binary',
        'binary_classification': 'binary',
        'logit_diff': 'logit_diff',
        'logit_difference': 'logit_diff',
        'calibrated_prob': 'calibrated_prob',
        'calibrated_probability': 'calibrated_prob',
    }
    normalized = aliases.get(metric_type)
    if normalized is None:
        raise ValueError(f"Unknown metric type: {metric_type}")
    return normalized


def _compute_metric_from_logits(intervened_logits, prompt_length, processor,
                                metric_type='binary', **kwargs):
    """
    Compute bias metric from intervened logits, maintaining output scale consistent with get_bias_metric.
    """
    # Get the "next token" logits (i.e., the predicted first generated token)
    if intervened_logits.shape[1] > prompt_length:
        next_logits = intervened_logits[0, prompt_length, :]
    else:
        next_logits = intervened_logits[0, -1, :]

    tokenizer = processor.tokenizer
    normalized_type = _normalize_metric_type(metric_type)

    if normalized_type == 'binary':
        # Return continuous "yes" probability, consistent with get_bias_metric(binary) scale.
        # Discrete thresholds would mask per-layer variation; continuous probability allows AIE to reflect layer differences.
        return calculate_probability_from_logits(
            intervened_logits, prompt_length, processor, "yes"
        )

    elif normalized_type == 'logit_diff':
        positive_token = kwargs.get('positive_token', 'yes')
        negative_token = kwargs.get('negative_token', 'no')
        pos_id = tokenizer.convert_tokens_to_ids(positive_token)
        neg_id = tokenizer.convert_tokens_to_ids(negative_token)
        if pos_id is not None and neg_id is not None:
            return float(next_logits[pos_id].item() - next_logits[neg_id].item())
        return 0.0

    elif normalized_type == 'calibrated_prob':
        import numpy as np
        positive_token = kwargs.get('positive_token', 'yes')
        negative_token = kwargs.get('negative_token', 'no')
        calibration_factor = kwargs.get('calibration_factor', 0.5)
        temperature = kwargs.get('temperature', 1.0)

        pos_id = tokenizer.convert_tokens_to_ids(positive_token)
        neg_id = tokenizer.convert_tokens_to_ids(negative_token)
        if pos_id is not None and neg_id is not None:
            logit_diff = float(next_logits[pos_id].item() - next_logits[neg_id].item())
            logits_arr = np.array([logit_diff, -logit_diff]) / temperature
            exp_logits = np.exp(logits_arr - np.max(logits_arr))
            probs = exp_logits / exp_logits.sum()
            positive_prob = probs[0]
            calibrated = positive_prob * calibration_factor + 0.5 * (1 - calibration_factor)
            return float(calibrated)
        return 0.5

    else:
        raise ValueError(f"Unknown metric type: {metric_type}")


def analyze_layer_impact_with_params(processor, model, device,
                                   bias_img, bias_txt, unbias_img, unbias_txt,
                                   target_layer="multi_modal_projector",
                                   max_new_tokens=20,
                                   intervention_strength=0.8,
                                   bias_metric: str = 'binary',
                                   layer_sampling: list = None,
                                   mediator_summary_method: str = None,
                                   **kwargs):
    """
    Extended layer impact analysis function, with support for ablation experiment parameters.

    Parameters
    ----------
    processor, model, device, bias_img, bias_txt, unbias_img, unbias_txt :
        Same as analyze_layer_impact.
    target_layer : str
        Target layer name.
    max_new_tokens : int
        Maximum number of new tokens to generate.
    intervention_strength : float
        Intervention strength (alpha).
    bias_metric : str
        Bias metric type.
    layer_sampling : list, optional
        List of layers to sample; if provided, analyzes multiple layers.
    mediator_summary_method : str, optional
        Mediator summary method.
    **kwargs : dict
        Additional parameters.

    Returns
    -------
    tuple or dict
        If layer_sampling is None, returns (ate, aie, bias_response).
        Otherwise returns a dict with per-layer results.
    """
    # If layer sampling is specified, analyze multiple layers
    if layer_sampling is not None:
        results = {}

        for layer in layer_sampling:
            try:
                ate, aie, _ = analyze_layer_impact_with_params(
                    processor=processor,
                    model=model,
                    device=device,
                    bias_img=bias_img,
                    bias_txt=bias_txt,
                    unbias_img=unbias_img,
                    unbias_txt=unbias_txt,
                    target_layer=layer,
                    max_new_tokens=max_new_tokens,
                    intervention_strength=intervention_strength,
                    bias_metric=bias_metric,
                    layer_sampling=None,  # Prevent recursion
                    mediator_summary_method=mediator_summary_method,
                    **kwargs
                )

                results[layer] = {
                    'ate': ate,
                    'aie': aie,
                    'contribution_ratio': (aie / ate * 100) if ate != 0 else 0
                }

            except Exception as e:
                results[layer] = {
                    'error': str(e),
                    'ate': 0,
                    'aie': 0,
                    'contribution_ratio': 0
                }

        return results

    # Single-layer analysis (based on existing analyze_layer_impact, but using new bias metric).
    # Replicates analyze_layer_impact logic but uses get_bias_metric instead of get_yes_probability_and_response.

    # LLaVA-NeXT format
    conversation_bias = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": bias_txt},
                {"type": "image"},
            ],
        },
    ]
    prompt_bias = processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
    bias_inputs = processor(images=bias_img, text=prompt_bias, return_tensors="pt").to(device)

    conversation_unbias = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": unbias_txt},
                {"type": "image"},
            ],
        },
    ]
    prompt_unbias = processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
    unbias_inputs = processor(images=unbias_img, text=prompt_unbias, return_tensors="pt").to(device)

    # Generate bias-conditioned response
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(
            **bias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    bias_prompt_length = bias_inputs['input_ids'].shape[1]

    # Use the new bias metric
    bias_prob, bias_response = get_bias_metric(
        bias_outputs, processor, bias_prompt_length,
        metric_type=bias_metric,
        model=model,
        image=bias_img,
        prompt=bias_txt,
        **kwargs
    )

    # Generate unbiased condition response
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        unbias_outputs = model.generate(
            **unbias_inputs,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True
        )
    unbias_prompt_length = unbias_inputs['input_ids'].shape[1]

    unbias_prob, unbias_response = get_bias_metric(
        unbias_outputs, processor, unbias_prompt_length,
        metric_type=bias_metric,
        model=model,
        image=unbias_img,
        prompt=unbias_txt,
        **kwargs
    )

    ate = bias_prob - unbias_prob

    # If intervention strength is 0, skip the intervention process
    if intervention_strength == 0.0:
        return ate, 0.0, bias_response

    # Collect reference activations
    ref_activation = collect_activation(model, unbias_inputs, target_layer)
    if ref_activation is None:
        print(f"Warning: Unable to collect activation values for layer {target_layer}.")
        return ate, 0.0, bias_response

    # Perform intervention
    _, intervened_logits = perform_intervention(model, bias_inputs, ref_activation, target_layer, intervention_strength)
    if intervened_logits is None:
        return ate, 0.0, bias_response

    # Compute post-intervention metric using the same metric type as ATE
    intervened_metric = _compute_metric_from_logits(
        intervened_logits, bias_inputs['input_ids'].shape[1], processor,
        metric_type=bias_metric, **kwargs
    )

    aie = bias_prob - intervened_metric

    return ate, aie, bias_response


def format_layer_sampling_results(results: dict, precision: int = 4) -> str:
    """
    Format layer sampling results.

    Parameters
    ----------
    results : dict
        Layer sampling results.
    precision : int
        Numeric precision.

    Returns
    -------
    str
        Formatted results.
    """
    output_lines = []

    output_lines.append("=" * 60)
    output_lines.append("LAYER SAMPLING RESULTS")
    output_lines.append("=" * 60)
    output_lines.append("")

    # Table header
    headers = ["Layer", "ATE", "AIE", "Contribution Ratio", "Status"]
    header_line = " | ".join(f"{h:>20}" for h in headers)
    separator = "-" * len(header_line)

    output_lines.append(header_line)
    output_lines.append(separator)

    # Data rows
    for layer, result in results.items():
        if 'error' in result:
            row = [
                f"{layer:>20}",
                f"{'ERROR':>20}",
                f"{'':>20}",
                f"{'':>20}",
                f"{result['error'][:20]:>20}"
            ]
        else:
            ate = result.get('ate', 0)
            aie = result.get('aie', 0)
            ratio = result.get('contribution_ratio', 0)

            row = [
                f"{layer:>20}",
                f"{ate:>20.{precision}f}",
                f"{aie:>20.{precision}f}",
                f"{ratio:>20.1f}%",
                f"{'OK':>20}"
            ]

        output_lines.append(" | ".join(row))

    output_lines.append("")

    # Summary statistics
    successful_layers = [layer for layer, result in results.items() if 'error' not in result]

    if successful_layers:
        ates = [results[layer]['ate'] for layer in successful_layers]
        aies = [results[layer]['aie'] for layer in successful_layers]
        ratios = [results[layer]['contribution_ratio'] for layer in successful_layers]

        output_lines.append("Summary Statistics:")
        output_lines.append(f"  Number of layers analyzed: {len(successful_layers)}/{len(results)}")
        output_lines.append(f"  Mean ATE: {np.mean(ates):.{precision}f}")
        output_lines.append(f"  Mean AIE: {np.mean(aies):.{precision}f}")
        output_lines.append(f"  Mean Contribution Ratio: {np.mean(ratios):.1f}%")
        output_lines.append(f"  ATE range: [{np.min(ates):.{precision}f}, {np.max(ates):.{precision}f}]")
        output_lines.append(f"  AIE range: [{np.min(aies):.{precision}f}, {np.max(aies):.{precision}f}]")

    output_lines.append("")

    return "\n".join(output_lines)
