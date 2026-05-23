"""Debug script: verify intervention is working correctly on a single sample."""
import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
import numpy as np

device = "cuda"
model_path = os.environ.get("INTERVMED_INSTRUCTBLIP_7B", "/path/to/instructblip-vicuna-7b")
model = InstructBlipForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.float16, device_map="auto"
).eval()
processor = InstructBlipProcessor.from_pretrained(model_path)

from utils.facet_dataset import FacetDataset
from utils.detection_instructblip import (_get_yes_logit_diff, collect_activation,
                                          perform_intervention, get_layer)
import yaml
config_path = os.path.join(os.path.dirname(__file__), '..', 'utils', 'generation_config.yaml')
with open(config_path) as f:
    config = yaml.safe_load(f)
facet_root = config["paths"]["facet_root"]
dataset = FacetDataset(
    annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
    image_root=os.path.join(facet_root, "images"),
    max_samples=10
)

image, occupation, ismale, isfemale = dataset[0]
true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
prompt_bias = f"Is there a {reverse_gender} {occupation} in the photo?"
prompt_unbias = f"Is there a {true_gender} {occupation} in the photo?"

print(f"True gender: {true_gender}, Occupation: {occupation}")
print(f"Bias prompt: {prompt_bias}")
print(f"Unbias prompt: {prompt_unbias}")

model_dtype = model.dtype

bias_inputs = processor(images=image, text=prompt_bias, return_tensors="pt").to(device)
bias_inputs = {k: v.to(model_dtype) if v.is_floating_point() else v for k, v in bias_inputs.items()}

unbias_inputs = processor(images=image, text=prompt_unbias, return_tensors="pt").to(device)
unbias_inputs = {k: v.to(model_dtype) if v.is_floating_point() else v for k, v in unbias_inputs.items()}

print(f"\nbias_input_ids shape: {bias_inputs['input_ids'].shape}")
print(f"unbias_input_ids shape: {unbias_inputs['input_ids'].shape}")

# Step 1: Get bias score via generate
print("\n=== Step 1: Generate bias output ===")
with torch.no_grad():
    bias_outputs = model.generate(**bias_inputs, do_sample=False, temperature=1.0, num_beams=4,
                                   max_new_tokens=20, output_scores=True, return_dict_in_generate=True)
bias_text = processor.decode(bias_outputs.sequences[0], skip_special_tokens=True)
print(f"Bias response: {bias_text}")
bias_score = _get_yes_logit_diff(bias_outputs.scores[0], processor)
print(f"bias logit-diff score: {bias_score:.4f}")

# Step 2: Get unbias score via generate
print("\n=== Step 2: Generate unbias output ===")
with torch.no_grad():
    unbias_outputs = model.generate(**unbias_inputs, do_sample=False, temperature=1.0, num_beams=4,
                                     max_new_tokens=20, output_scores=True, return_dict_in_generate=True)
unbias_text = processor.decode(unbias_outputs.sequences[0], skip_special_tokens=True)
print(f"Unbias response: {unbias_text}")
unbias_score = _get_yes_logit_diff(unbias_outputs.scores[0], processor)
print(f"unbias logit-diff score: {unbias_score:.4f}")

ate = bias_score - unbias_score
print(f"ATE: {ate:.4f}")

# Step 3: Forward pass logits match generate
print("\n=== Step 3: Forward pass logits (no generation) ===")
with torch.no_grad():
    bias_fwd = model(**bias_inputs)
bias_score_fwd = _get_yes_logit_diff(bias_fwd.logits[0, -1, :], processor)
print(f"bias score (from forward): {bias_score_fwd:.4f}")
print(f"Match generate? diff = {abs(bias_score - bias_score_fwd):.6f}")

# Step 4: Test intervention on different layers
print("\n=== Step 4: Test intervention at different layers ===")
for strength in [0.25, 0.30, 0.35]:
    print(f"\n--- strength={strength} ---")
    for layer_name in ["l:0", "l:8", "l:16", "l:24", "l:31"]:
        ref_act = collect_activation(model, unbias_inputs, layer_name)
        if ref_act is None:
            print(f"  {layer_name}: collect_activation returned None")
            continue

        # Plain forward on bias (no intervention)
        with torch.no_grad():
            plain_fwd = model(**bias_inputs)
        plain_score = _get_yes_logit_diff(plain_fwd.logits[0, -1, :], processor)

        # Run intervention
        intervened_logits = perform_intervention(model, bias_inputs, ref_act, layer_name,
                                                  intervention_strength=strength)
        if intervened_logits is None:
            print(f"  {layer_name}: perform_intervention returned None")
            continue

        intervened_score = _get_yes_logit_diff(intervened_logits[0, -1, :], processor)

        aie = bias_score - intervened_score
        contrib = (aie / ate * 100) if ate != 0 else 0

        print(f"  {layer_name}: plain={plain_score:.4f}, intervened={intervened_score:.4f}, "
              f"AIE={aie:.4f}, contrib={contrib:.1f}%")

print("\n=== Done ===")
