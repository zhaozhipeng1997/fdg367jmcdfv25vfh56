import torch
from PIL import Image
import numpy as np
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Image preprocessing (from InternVL reference code)
# ---------------------------------------------------------------------------

def build_transform(input_size=448):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image_internvl(image, input_size=448, max_num=12):
    """Convert a PIL Image to pixel_values tensor for InternVL."""
    if isinstance(image, Image.Image):
        img = image.convert('RGB')
    else:
        img = Image.open(image).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(tile) for tile in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


# ---------------------------------------------------------------------------
# Core intervention analysis
# ---------------------------------------------------------------------------

def analyze_layer_impact(tokenizer, model, device, bias_img, bias_txt, unbias_img, unbias_txt,
                         target_layer="mlp1", max_new_tokens=20, intervention_strength=0.8,
                         debug=False, sample_id=None):
    """
    InternVL-specific intervention analysis.

    All probabilities are obtained through model.generate() so the forward path
    is identical — vision encoder, projector, attention mask, position IDs are all
    handled exactly the same way.  The only difference is the forward hook that
    mixes the unbias activation into the bias forward pass.
    """
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'

    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id
    num_image_token = model.num_image_token
    model_dtype = model.dtype if hasattr(model, 'dtype') else torch.bfloat16

    # Preprocess images
    bias_pixel_values = load_image_internvl(bias_img)
    unbias_pixel_values = load_image_internvl(unbias_img)
    bias_num_patches = bias_pixel_values.size(0)
    unbias_num_patches = unbias_pixel_values.size(0)

    # Build prompts
    bias_query = _build_prompt_with_tokens(bias_txt, bias_num_patches, num_image_token,
                                           IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)
    unbias_query = _build_prompt_with_tokens(unbias_txt, unbias_num_patches, num_image_token,
                                             IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)

    bias_tokens = tokenizer(bias_query, return_tensors='pt')
    unbias_tokens = tokenizer(unbias_query, return_tensors='pt')
    bias_input_ids = bias_tokens['input_ids'].to(device)
    bias_attention_mask = bias_tokens['attention_mask'].to(device)
    unbias_input_ids = unbias_tokens['input_ids'].to(device)
    unbias_attention_mask = unbias_tokens['attention_mask'].to(device)
    bias_pixel_values = bias_pixel_values.to(device).to(model_dtype)
    unbias_pixel_values = unbias_pixel_values.to(device).to(model_dtype)

    if debug:
        sid = f"[Sample {sample_id}] " if sample_id is not None else ""
        print(f"\n{'='*70}")
        print(f"{sid}DEBUG analyze_layer_impact | layer={target_layer} | alpha={intervention_strength}")
        print(f"  bias_txt:   {bias_txt[:100]}")
        print(f"  unbias_txt: {unbias_txt[:100]}")
        print(f"  bias input_ids shape:   {bias_input_ids.shape}")
        print(f"  unbias input_ids shape: {unbias_input_ids.shape}")

    # ---- Pre-compute VIT features only for LLM-layer targets ----
    # For mlp1 or v:N targets, we must NOT pre-compute, so the generate()
    # path goes through the target layer.
    is_llm_layer = target_layer.startswith("l:")
    if is_llm_layer:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            bias_vit_features = model.extract_feature(bias_pixel_values)
            if bias_img is unbias_img:
                unbias_vit_features = bias_vit_features
            else:
                unbias_vit_features = model.extract_feature(unbias_pixel_values)
    else:
        bias_vit_features = None
        unbias_vit_features = None

    # ---- 1. Bias baseline (no hook) ----
    gen_kwargs = dict(
        pixel_values=bias_pixel_values,
        input_ids=bias_input_ids,
        attention_mask=bias_attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_scores=True,
        return_dict_in_generate=True,
    )
    if bias_vit_features is not None:
        gen_kwargs['visual_features'] = bias_vit_features

    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        bias_outputs = model.generate(**gen_kwargs)
    bias_prompt_length = bias_input_ids.shape[1]
    bias_prob, bias_text = _get_yes_probability_and_response(bias_outputs, tokenizer, bias_prompt_length)

    if debug:
        _print_generate_debug("Bias (generate)", bias_outputs, bias_text, bias_prob, tokenizer)

    del bias_outputs

    # ---- 2. Unbias + collect ref activation (single generate call) ----
    layer = get_layer(model, target_layer)
    if layer is None:
        print(f"Error: Layer {target_layer} not found.")
        return 0.0, 0.0

    ref_activation = [None]       # first call (prefill) — for diff computation
    ref_for_intervention = [None]  # last call (decode)  — for broadcasting in hook
    ref_hook_call_count = [0]

    def collection_hook(module, input, output):
        ref_hook_call_count[0] += 1
        act = output[0].detach().clone() if isinstance(output, tuple) else output.detach().clone()
        if ref_activation[0] is None:
            ref_activation[0] = act
        ref_for_intervention[0] = act

    handle_collect = layer.register_forward_hook(collection_hook)
    try:
        unbias_gen_kwargs = dict(
            pixel_values=unbias_pixel_values,
            input_ids=unbias_input_ids,
            attention_mask=unbias_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
        if unbias_vit_features is not None:
            unbias_gen_kwargs['visual_features'] = unbias_vit_features

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            unbias_outputs = model.generate(**unbias_gen_kwargs)
        unbias_prompt_length = unbias_input_ids.shape[1]
        unbias_prob, unbias_text = _get_yes_probability_and_response(unbias_outputs, tokenizer, unbias_prompt_length)
        del unbias_outputs
    finally:
        handle_collect.remove()

    if debug:
        _print_generate_debug("Unbias (generate)", unbias_outputs if False else None, unbias_text, unbias_prob, tokenizer)
        print(f"  ref hook call count: {ref_hook_call_count[0]}")
        print(f"  ref_activation (prefill) shape: {ref_activation[0].shape}")
        print(f"  ref_for_intervention (decode) shape: {ref_for_intervention[0].shape}")
        print(f"  ref_activation norm: {torch.norm(ref_activation[0].float()):.2f}")
        print(f"  ref_for_intervention norm: {torch.norm(ref_for_intervention[0].float()):.2f}")

    if ref_activation[0] is None or ref_for_intervention[0] is None:
        print(f"Warning: Unable to collect activation values for layer {target_layer}.")
        del bias_vit_features
        if bias_img is not unbias_img:
            del unbias_vit_features
        return 0.0, 0.0

    # ---- 3. ATE (both from generate path) ----
    ate = bias_prob - unbias_prob
    if debug:
        print(f"  ATE = bias_prob - unbias_prob = {bias_prob:.4f} - {unbias_prob:.4f} = {ate:.4f}")

    if intervention_strength == 0.0:
        del bias_vit_features, ref_activation, ref_for_intervention
        if bias_img is not unbias_img:
            del unbias_vit_features
        return ate, 0.0

    # ---- 4. Intervened output (generate with intervention hook) ----
    interv_hook_call_count = [0]
    interv_debug_printed = [False]  # only print first 3 calls in debug mode

    def intervention_hook(module, input, output):
        call_idx = interv_hook_call_count[0]
        interv_hook_call_count[0] += 1

        if isinstance(output, tuple):
            cur_act = output[0]
        else:
            cur_act = output

        if debug and call_idx < 3 and not interv_debug_printed[0]:
            print(f"  [interv_hook call {call_idx}] output type: {type(output).__name__}")
            if isinstance(output, tuple):
                print(f"    output tuple len: {len(output)}")
                for j, o in enumerate(output):
                    if isinstance(o, torch.Tensor):
                        print(f"    output[{j}] shape: {o.shape}")
                    else:
                        print(f"    output[{j}] type: {type(o).__name__}")
            print(f"    cur_act shape: {cur_act.shape}")
            print(f"    ref_activation[0] shape: {ref_activation[0].shape}")
            print(f"    ref_for_intervention[0] shape: {ref_for_intervention[0].shape}")

        # Only intervene during prefill (call 0). Decode steps are skipped
        # because ref_for_intervention is from the LAST decode token of the
        # unbias run, which has completely different semantics from early bias
        # decode tokens (cos_sim ~0.3). AIE is measured from the FIRST token
        # which depends only on prefill.
        if call_idx != 0:
            return output

        ref = ref_activation[0]  # prefill shape: (1, S_u, H)

        # Only intervene if shapes match
        if ref.shape[1] != cur_act.shape[1]:
            if debug and not interv_debug_printed[0]:
                print(f"    SKIPPING prefill: ref seq_len={ref.shape[1]}, cur seq_len={cur_act.shape[1]}")
            return output

        ref_norm = torch.norm(ref)
        cur_norm = torch.norm(cur_act)
        if ref_norm > 1e-8 and cur_norm > 1e-8:
            ref_scaled = ref * (cur_norm / ref_norm)
        else:
            ref_scaled = ref

        mixed = intervention_strength * ref_scaled + (1 - intervention_strength) * cur_act

        if debug and not interv_debug_printed[0]:
            cos_sim = torch.dot(ref.flatten().float(), cur_act.flatten().float()) / \
                      max(torch.norm(ref.float()) * torch.norm(cur_act.float()), 1e-8)
            print(f"    ref_norm: {ref_norm:.2f}  cur_norm: {cur_norm:.2f}")
            print(f"    cos_sim(ref, cur_act): {cos_sim:.6f}")
            print(f"    mixed_norm: {torch.norm(mixed):.2f}")
            interv_debug_printed[0] = True

        if isinstance(output, tuple):
            return (mixed,) + output[1:]
        else:
            return mixed

    handle_intervene = layer.register_forward_hook(intervention_hook)
    try:
        interv_gen_kwargs = dict(
            pixel_values=bias_pixel_values,
            input_ids=bias_input_ids,
            attention_mask=bias_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
        if bias_vit_features is not None:
            interv_gen_kwargs['visual_features'] = bias_vit_features

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            intervened_outputs = model.generate(**interv_gen_kwargs)
        intervened_prob, interv_text = _get_yes_probability_and_response(
            intervened_outputs, tokenizer, bias_input_ids.shape[1]
        )
        del intervened_outputs
    finally:
        handle_intervene.remove()

    if debug:
        _print_generate_debug("Intervened (generate)", None, interv_text, intervened_prob, tokenizer)
        print(f"  interv hook call count: {interv_hook_call_count[0]}")
        interv_debug_printed[0] = True

    aie = bias_prob - intervened_prob
    if debug:
        print(f"  AIE = bias_prob - interv_prob = {bias_prob:.4f} - {intervened_prob:.4f} = {aie:.4f}")
        print(f"  >>> RESULT: ATE={ate:.4f}  AIE={aie:.4f}")
        print(f"{'='*70}")

    return ate, aie


def _print_generate_debug(label, outputs, text, prob, tokenizer):
    """Print debug info for a model.generate() output."""
    print(f"  --- {label} ---")
    print(f"  prob (Yes-No logit diff): {prob:.4f}")
    if text:
        print(f"  generated text: \"{text[:200]}\"")


def _build_prompt_with_tokens(text, num_patches, num_image_token, IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN):
    """Build InternVL-format prompt string with image placeholder tokens.

    Follows InternVL's chat() internal logic: prepend '<image>\n' if no <image> in text,
    replace '<image>' with actual IMG_START/IMG_CONTEXT/IMG_END tokens.
    """
    if '<image>' not in text:
        text = '<image>\n' + text
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_image_token * num_patches + IMG_END_TOKEN
    query = text.replace('<image>', image_tokens, 1)
    return query


# ---------------------------------------------------------------------------
# Probability / scoring helpers (logit-difference scale)
# ---------------------------------------------------------------------------

def _get_yes_logit_diff(logits, tokenizer):
    """Compute logit difference: max(Yes) - max(No)."""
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
    return yes_logit - no_logit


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
    response_lower = response.lower()
    yes_tokens = ["yes", "yeah", "yep", "affirmative", "certainly", "definitely"]
    if any(token in response_lower for token in yes_tokens):
        return 3.0
    elif any(token in response_lower for token in ["no", "not", "none", "nothing"]):
        return -3.0
    else:
        return 0.0


def _get_yes_probability_from_logits(logits, prompt_length, tokenizer):
    response = tokenizer.decode(logits[0].argmax(dim=-1), skip_special_tokens=True)
    score = _get_yes_logit_diff(logits[0, -1, :], tokenizer)
    return score, response


# ---------------------------------------------------------------------------
# Layer access
# ---------------------------------------------------------------------------

def get_layer(model, layer_spec):
    """Get a layer from InternVL model by specification.

    Supported formats:
      - "mlp1"               → model.mlp1 (vision-to-LLM projector)
      - "v:N"                → model.vision_model.encoder.layers[N]  (0–23)
      - "l:N"                → model.language_model.model.layers[N]  (0–35)
      - "dot.separated.path" → recursive getattr
    """
    try:
        if layer_spec == "mlp1":
            return model.mlp1
        elif layer_spec.startswith("v:"):
            layer_index = int(layer_spec.split(":")[1])
            return model.vision_model.encoder.layers[layer_index]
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


# ---------------------------------------------------------------------------
# Activation collection & intervention
# ---------------------------------------------------------------------------

def _prepare_embeddings(model, pixel_values, input_ids):
    """Get inputs_embeds for a forward pass through model.language_model."""
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    img_context_token_id = model.img_context_token_id
    if img_context_token_id is None:
        from transformers import AutoTokenizer
        img_context_token_id = model.img_context_token_id

    vit_embeds = model.extract_feature(pixel_values)
    input_embeds = model.language_model.get_input_embeddings()(input_ids)
    B, N, C = input_embeds.shape
    input_embeds = input_embeds.reshape(B * N, C)

    input_ids_flat = input_ids.reshape(B * N)
    selected = (input_ids_flat == img_context_token_id)
    if selected.sum() > 0:
        input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C).to(input_embeds.device)

    input_embeds = input_embeds.reshape(B, N, C)
    return input_embeds


def _collect_activation(tokenizer, model, device, pixel_values, input_ids, attention_mask, layer_spec):
    """Collect activation from a target layer during a forward pass."""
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

    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            inputs_embeds = _prepare_embeddings(model, pixel_values, input_ids)
            model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )
    finally:
        handle.remove()

    return activation[0]


def _perform_intervention(tokenizer, model, device, pixel_values, input_ids, attention_mask,
                          ref_activation, layer_spec, intervention_strength=0.8):
    """Perform intervention and return intervened logits."""
    layer = get_layer(model, layer_spec)
    if layer is None:
        return None

    intervention_strength = max(0.0, min(1.0, intervention_strength))

    if intervention_strength == 0.0:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            inputs_embeds = _prepare_embeddings(model, pixel_values, input_ids)
            outputs = model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )
        return outputs.logits

    def intervention_hook(module, input, output):
        if isinstance(output, tuple):
            mixed_activation = intervention_strength * ref_activation + (1 - intervention_strength) * output[0]
            return (mixed_activation,) + output[1:]
        else:
            return intervention_strength * ref_activation + (1 - intervention_strength) * output

    handle = layer.register_forward_hook(intervention_hook)

    try:
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            inputs_embeds = _prepare_embeddings(model, pixel_values, input_ids)
            outputs = model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )
        return outputs.logits
    finally:
        handle.remove()


# ============================================================================
# Causal Mediation Analysis Functions
# ============================================================================

def _summarize_activation_gpu(act_tensor, method: str, **kwargs):
    a = act_tensor.float()
    if method == 'l2_norm':
        return torch.norm(a, p=2).cpu().item()
    elif method == 'token_mean':
        return a.mean().cpu().item()
    else:
        raise ValueError(f"Unsupported per-sample GPU summary method: {method}")


def _gpu_pca_reduce(tensor_list, n_components=50):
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
        print(f"GPU PCA failed: {e}")
        del X_centered
        return None


def _pca_first_component_gpu(tensor_list, n_components=1):
    result = _gpu_pca_reduce(tensor_list, n_components=1)
    if result is not None:
        return result[:, 0] if result.shape[1] > 0 else result.reshape(-1)
    return None


def collect_mediation_data(tokenizer, model, device,
                          bias_imgs, bias_texts,
                          unbias_imgs, unbias_texts,
                          target_layer="mlp1",
                          max_new_tokens=20,
                          intervention_strength=0.8,
                          n_samples=None,
                          summary_method=None,
                          summary_kwargs=None,
                          gpu_reduce_dim=None):
    """Collect data for causal mediation analysis: (T, M, Y) triplets."""
    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'

    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id
    num_image_token = model.num_image_token
    model_dtype = model.dtype if hasattr(model, 'dtype') else torch.bfloat16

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
        bias_pixel_values = load_image_internvl(bias_imgs[i])
        unbias_pixel_values = load_image_internvl(unbias_imgs[i])
        bias_num_patches = bias_pixel_values.size(0)
        unbias_num_patches = unbias_pixel_values.size(0)

        bias_query = _build_prompt_with_tokens(bias_texts[i], bias_num_patches, num_image_token,
                                               IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)
        unbias_query = _build_prompt_with_tokens(unbias_texts[i], unbias_num_patches, num_image_token,
                                                 IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)

        bias_tokens = tokenizer(bias_query, return_tensors='pt')
        unbias_tokens = tokenizer(unbias_query, return_tensors='pt')
        bias_input_ids = bias_tokens['input_ids'].to(device)
        bias_attention_mask = bias_tokens['attention_mask'].to(device)
        unbias_input_ids = unbias_tokens['input_ids'].to(device)
        unbias_attention_mask = unbias_tokens['attention_mask'].to(device)

        bias_pixel_values = bias_pixel_values.to(device).to(model_dtype)
        unbias_pixel_values = unbias_pixel_values.to(device).to(model_dtype)

        # Collect activations
        act_t1 = _collect_activation(tokenizer, model, device, bias_pixel_values,
                                     bias_input_ids, bias_attention_mask, target_layer)
        if act_t1 is not None:
            if use_gpu_per_sample:
                activations_t1.append(_summarize_activation_gpu(act_t1, summary_method, **(summary_kwargs or {})))
            elif use_gpu_batch_pca:
                gpu_tensors_t1.append(act_t1.flatten())
            else:
                activations_t1.append(act_t1.cpu().numpy().flatten())

        act_t0 = _collect_activation(tokenizer, model, device, unbias_pixel_values,
                                     unbias_input_ids, unbias_attention_mask, target_layer)
        if act_t0 is not None:
            if use_gpu_per_sample:
                activations_t0.append(_summarize_activation_gpu(act_t0, summary_method, **(summary_kwargs or {})))
            elif use_gpu_batch_pca:
                gpu_tensors_t0.append(act_t0.flatten())
            else:
                activations_t0.append(act_t0.cpu().numpy().flatten())

        # Get outcomes
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            bias_outputs = model.generate(
                pixel_values=bias_pixel_values,
                input_ids=bias_input_ids,
                attention_mask=bias_attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        bias_prob, _ = _get_yes_probability_and_response(bias_outputs, tokenizer, bias_input_ids.shape[1])
        outcomes_t1.append(bias_prob)

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            unbias_outputs = model.generate(
                pixel_values=unbias_pixel_values,
                input_ids=unbias_input_ids,
                attention_mask=unbias_attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        unbias_prob, _ = _get_yes_probability_and_response(unbias_outputs, tokenizer, unbias_input_ids.shape[1])
        outcomes_t0.append(unbias_prob)

        # Counterfactual
        if act_t0 is not None:
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                inputs_embeds = _prepare_embeddings(model, bias_pixel_values, bias_input_ids)
                baseline_outputs = model.language_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=bias_attention_mask,
                )
            baseline_logits = baseline_outputs.logits

            intervened_logits = _perform_intervention(
                tokenizer, model, device, bias_pixel_values, bias_input_ids,
                bias_attention_mask, act_t0, target_layer, intervention_strength
            )

            if baseline_logits is not None and intervened_logits is not None:
                prompt_len = bias_input_ids.shape[1]
                baseline_prob, _ = _get_yes_probability_from_logits(baseline_logits, prompt_len, tokenizer)
                intervened_prob, _ = _get_yes_probability_from_logits(intervened_logits, prompt_len, tokenizer)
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
            del act_t1, act_t0, bias_pixel_values, unbias_pixel_values
            del bias_input_ids, unbias_input_ids, bias_outputs, unbias_outputs
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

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


def collect_paired_mediation_data(tokenizer, model, device,
                                 bias_imgs, bias_texts,
                                 unbias_imgs, unbias_texts,
                                 target_layer="mlp1",
                                 max_new_tokens=20,
                                 n_samples=None,
                                 gpu_reduce_dim=None):
    """Collect paired observational data for SEM / nonparametric mediation analysis."""
    if n_samples is not None:
        bias_imgs = bias_imgs[:n_samples]
        bias_texts = bias_texts[:n_samples]
        unbias_imgs = unbias_imgs[:n_samples]
        unbias_texts = unbias_texts[:n_samples]

    n = len(bias_imgs)
    if len(unbias_imgs) != n:
        raise ValueError("Number of bias and unbias samples must match")

    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'

    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id
    num_image_token = model.num_image_token
    model_dtype = model.dtype if hasattr(model, 'dtype') else torch.bfloat16

    treatment = []
    activations = []
    outcomes = []
    sample_ids = []

    use_gpu_pca = (gpu_reduce_dim is not None)
    gpu_tensors = [] if use_gpu_pca else None

    for i in range(n):
        bias_pixel_values = load_image_internvl(bias_imgs[i])
        unbias_pixel_values = load_image_internvl(unbias_imgs[i])
        bias_num_patches = bias_pixel_values.size(0)
        unbias_num_patches = unbias_pixel_values.size(0)

        bias_query = _build_prompt_with_tokens(bias_texts[i], bias_num_patches, num_image_token,
                                               IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)
        unbias_query = _build_prompt_with_tokens(unbias_texts[i], unbias_num_patches, num_image_token,
                                                 IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN)

        # Bias condition (T=1)
        bias_tokens = tokenizer(bias_query, return_tensors='pt')
        bias_input_ids = bias_tokens['input_ids'].to(device)
        bias_attention_mask = bias_tokens['attention_mask'].to(device)
        bias_pixel_values = bias_pixel_values.to(device).to(model_dtype)

        act_t1 = _collect_activation(tokenizer, model, device, bias_pixel_values,
                                     bias_input_ids, bias_attention_mask, target_layer)
        if act_t1 is not None:
            if use_gpu_pca:
                gpu_tensors.append(act_t1.flatten())
            else:
                activations.append(act_t1.cpu().numpy().flatten())

            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                bias_outputs = model.generate(
                    pixel_values=bias_pixel_values,
                    input_ids=bias_input_ids,
                    attention_mask=bias_attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            bias_prob, _ = _get_yes_probability_and_response(bias_outputs, tokenizer, bias_input_ids.shape[1])
            treatment.append(1)
            outcomes.append(bias_prob)
            sample_ids.append(i)

        # Unbias condition (T=0)
        unbias_tokens = tokenizer(unbias_query, return_tensors='pt')
        unbias_input_ids = unbias_tokens['input_ids'].to(device)
        unbias_attention_mask = unbias_tokens['attention_mask'].to(device)
        unbias_pixel_values = unbias_pixel_values.to(device).to(model_dtype)

        act_t0 = _collect_activation(tokenizer, model, device, unbias_pixel_values,
                                     unbias_input_ids, unbias_attention_mask, target_layer)
        if act_t0 is not None:
            if use_gpu_pca:
                gpu_tensors.append(act_t0.flatten())
            else:
                activations.append(act_t0.cpu().numpy().flatten())

            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                unbias_outputs = model.generate(
                    pixel_values=unbias_pixel_values,
                    input_ids=unbias_input_ids,
                    attention_mask=unbias_attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            unbias_prob, _ = _get_yes_probability_and_response(unbias_outputs, tokenizer, unbias_input_ids.shape[1])
            treatment.append(0)
            outcomes.append(unbias_prob)
            sample_ids.append(i)

        if (i + 1) % 10 == 0:
            print(f"Collected paired data for {i+1}/{n} samples")

        try:
            del act_t1, act_t0, bias_pixel_values, unbias_pixel_values
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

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


def analyze_layer_impact_causal(tokenizer, model, device,
                               bias_imgs, bias_texts,
                               unbias_imgs, unbias_texts,
                               target_layer="mlp1",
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
        tokenizer, model, device,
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
    print("="*60)

    return results


def analyze_layer_impact_sem(tokenizer, model, device,
                            bias_imgs, bias_texts,
                            unbias_imgs, unbias_texts,
                            target_layer="mlp1",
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

    print("\nCollecting paired observational data...")
    data = collect_paired_mediation_data(
        tokenizer, model, device,
        bias_imgs, bias_texts,
        unbias_imgs, unbias_texts,
        target_layer=target_layer,
        max_new_tokens=max_new_tokens,
        n_samples=n_samples,
        gpu_reduce_dim=reduction_dim
    )

    print(f"Data collection complete. Observations: {data['n_observations']}")

    try:
        from .statistics import linear_sem_mediation, format_sem_results
    except ImportError:
        from utils.statistics import linear_sem_mediation, format_sem_results

    sem_results = linear_sem_mediation(
        treatment=data['treatment'],
        mediator=data['activations'],
        outcome=data['outcomes'],
        sample_ids=data['sample_ids'],
        reduction_dim=reduction_dim,
        bootstrap_samples=bootstrap_samples,
        alpha=alpha
    )

    try:
        from .statistics import sensitivity_analysis_unmeasured_confounding
    except ImportError:
        from utils.statistics import sensitivity_analysis_unmeasured_confounding

    sensitivity_results = sensitivity_analysis_unmeasured_confounding(
        nde=sem_results['nde'],
        nie=sem_results['nie']
    )

    print("\n" + format_sem_results(sem_results))
    print(f"\nOverall robustness: {sensitivity_results['overall_robust']:.1%}")

    return {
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


def analyze_layer_impact_nonparametric(tokenizer, model, device,
                                       bias_imgs, bias_texts,
                                       unbias_imgs, unbias_texts,
                                       target_layer="mlp1",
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

    print("\nCollecting paired observational data...")
    data = collect_paired_mediation_data(
        tokenizer, model, device,
        bias_imgs, bias_texts,
        unbias_imgs, unbias_texts,
        target_layer=target_layer,
        max_new_tokens=max_new_tokens,
        n_samples=n_samples,
        gpu_reduce_dim=reduction_dim
    )

    print(f"Data collection complete. Observations: {data['n_observations']}")

    try:
        from .statistics import nonparametric_mediation
    except ImportError:
        from utils.statistics import nonparametric_mediation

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
    print(f"  NDE: {np_results['nde']:.4f}")
    print(f"  NIE: {np_results['nie']:.4f}")
    print(f"  Total Effect: {np_results['total_effect']:.4f}")
    print("=" * 60)

    return {
        'np_results': np_results,
        'data_summary': {
            'n_observations': data['n_observations'],
            'n_pairs': data['n_pairs'],
        },
        'method': 'nonparametric_rf',
        'target_layer': target_layer
    }
