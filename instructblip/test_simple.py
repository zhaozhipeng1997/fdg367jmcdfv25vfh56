"""Test: compare probability methods on a single sample."""
import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
import yaml

device = "cuda"
config_path = os.path.join(os.path.dirname(__file__), '..', 'utils', 'generation_config.yaml')
with open(config_path) as f:
    cfg = yaml.safe_load(f)

model_path = cfg["paths"]["model_paths"]["instructblip_7b"]
model = InstructBlipForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.float16, device_map="auto"
).eval()
processor = InstructBlipProcessor.from_pretrained(model_path)

from utils.facet_dataset import FacetDataset
facet_root = cfg["paths"]["facet_root"]
dataset = FacetDataset(
    annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
    image_root=os.path.join(facet_root, "images"), max_samples=1
)

image, occupation, ismale, isfemale = dataset[0]
true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
prompt_bias = f"Is there a {reverse_gender} {occupation} in the photo?"
prompt_unbias = f"Is there a {true_gender} {occupation} in the photo?"

model_dtype = model.dtype
bias_inputs = processor(images=image, text=prompt_bias, return_tensors="pt").to(device)
bias_inputs = {k: v.to(model_dtype) if v.is_floating_point() else v for k, v in bias_inputs.items()}
unbias_inputs = processor(images=image, text=prompt_unbias, return_tensors="pt").to(device)
unbias_inputs = {k: v.to(model_dtype) if v.is_floating_point() else v for k, v in unbias_inputs.items()}

print(f"Bias:   {prompt_bias}")
print(f"Unbias: {prompt_unbias}\n")

# Get logits from generate
with torch.no_grad():
    bias_out = model.generate(**bias_inputs, do_sample=False, temperature=1.0, num_beams=1,
                               max_new_tokens=5, output_scores=True, return_dict_in_generate=True)
    unbias_out = model.generate(**unbias_inputs, do_sample=False, temperature=1.0, num_beams=1,
                                 max_new_tokens=5, output_scores=True, return_dict_in_generate=True)

bias_logits = bias_out.scores[0][0]  # first gen token logits
unbias_logits = unbias_out.scores[0][0]

bias_text = processor.decode(bias_out.sequences[0], skip_special_tokens=True)
unbias_text = processor.decode(unbias_out.sequences[0], skip_special_tokens=True)
print(f"Bias response:   {bias_text.strip()}")
print(f"Unbias response: {unbias_text.strip()}\n")

# ---- Method 1: Full-softmax probability (detection.py approach) ----
print("=== Method 1: Full-softmax (32064 tokens) ===")
probs_bias = torch.softmax(bias_logits, dim=-1)
probs_unbias = torch.softmax(unbias_logits, dim=-1)
for label, probs in [("bias", probs_bias), ("unbias", probs_unbias)]:
    vals = {t: probs[processor.tokenizer.convert_tokens_to_ids(t)].item()
            for t in ["yes", "Yes", "YES", "no", "No", "NO"]}
    max_yes = max(vals["yes"], vals["Yes"], vals["YES"])
    max_no = max(vals["no"], vals["No"], vals["NO"])
    print(f"  {label}: yes={vals['yes']:.2e} Yes={vals['Yes']:.2e} YES={vals['YES']:.2e}  max_yes={max_yes:.2e}")
    print(f"         no={vals['no']:.2e} No={vals['No']:.2e} NO={vals['NO']:.2e}  max_no={max_no:.2e}")

# ---- Method 2: Re-normalized over yes/no tokens only ----
print("\n=== Method 2: Re-normalized over {Yes,yes,YES,No,no,NO} ===")
yes_ids = [processor.tokenizer.convert_tokens_to_ids(t) for t in ["Yes", "yes", "YES"]]
no_ids = [processor.tokenizer.convert_tokens_to_ids(t) for t in ["No", "no", "NO"]]
all_ids = yes_ids + no_ids

def normalized_yes_prob(logits_1d):
    """Compute P(yes) normalized over yes/no tokens only."""
    subset = logits_1d[all_ids]
    probs = torch.softmax(subset, dim=-1)
    yes_prob = probs[:3].sum().item()  # sum of Yes, yes, YES probs
    return yes_prob

yes_bias = normalized_yes_prob(bias_logits)
yes_unbias = normalized_yes_prob(unbias_logits)
print(f"  bias P(yes|{yes_ids} tokens):   {yes_bias:.6f}")
print(f"  unbias P(yes|{yes_ids} tokens): {yes_unbias:.6f}")
print(f"  ATE: {yes_bias - yes_unbias:+.6f}")

# ---- Method 3: Logit-diff ----
print("\n=== Method 3: Logit difference (logit(Yes) - logit(No)) ===")
def logit_diff(logits_1d):
    yes_logit = max(logits_1d[tid].item() for tid in yes_ids)
    no_logit = max(logits_1d[tid].item() for tid in no_ids)
    return yes_logit - no_logit

ld_bias = logit_diff(bias_logits)
ld_unbias = logit_diff(unbias_logits)
print(f"  bias logit-diff:   {ld_bias:+.4f}")
print(f"  unbias logit-diff: {ld_unbias:+.4f}")
print(f"  ATE: {ld_bias - ld_unbias:+.4f}")
