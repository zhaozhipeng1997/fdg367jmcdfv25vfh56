#!/usr/bin/env python3
"""
Extract key metrics from intervention experiment result files across all models.
Generates a summary CSV/Excel for analysis.
"""

import os
import re
import pandas as pd
from pathlib import Path


def extract_stats_block(section, prefix=''):
    """Extract detailed stats from a results block (Mean, CI, Sample Size, Std, SE, t-stat, p-value, Cohen's d, Significant)."""
    stats = {}

    # Mean
    mean_match = re.search(r'Mean:\s*([-\d.]+)', section)
    if mean_match:
        stats[f'{prefix}Mean'] = float(mean_match.group(1))

    # 95% Confidence Interval
    ci_match = re.search(r'95%\s*Confidence Interval:\s*\[([-\d.]+),\s*([-\d.]+)\]', section)
    if ci_match:
        stats[f'{prefix}CI_lower'] = float(ci_match.group(1))
        stats[f'{prefix}CI_upper'] = float(ci_match.group(2))

    # Sample Size
    sample_match = re.search(r'Sample Size:\s*(\d+)', section)
    if sample_match:
        stats[f'{prefix}Sample_Size'] = int(sample_match.group(1))

    # Standard Deviation
    std_match = re.search(r'Standard Deviation:\s*([-\d.]+)', section)
    if std_match:
        stats[f'{prefix}Std'] = float(std_match.group(1))

    # Standard Error
    se_match = re.search(r'Standard Error:\s*([-\d.]+)', section)
    if se_match:
        stats[f'{prefix}SE'] = float(se_match.group(1))

    # t-statistic
    tstat_match = re.search(r't-statistic:\s*([-\d.]+)', section)
    if tstat_match:
        stats[f'{prefix}tstat'] = float(tstat_match.group(1))

    # p-value
    pval_match = re.search(r'p-value:\s*([\d.]+)', section)
    if pval_match:
        stats[f'{prefix}pvalue'] = float(pval_match.group(1))

    # Cohen's d
    cohens_match = re.search(r"Cohen's d:\s*([-\d.]+)", section)
    if cohens_match:
        stats[f'{prefix}cohens_d'] = float(cohens_match.group(1))

    # Significant
    sig_match = re.search(r'Significant \(α=0\.05\):\s*(Yes|No)', section)
    if sig_match:
        stats[f'{prefix}Significant'] = sig_match.group(1)

    return stats


def extract_results_from_file(file_path):
    """Extract key metrics from a single result file."""
    fname = Path(file_path).name
    results = {
        'file': fname,
        'layer': Path(file_path).stem,
    }

    # Extract InternVL filename layer and alpha, e.g. internvl_l0_a01.txt
    internvl_match = re.match(r'internvl_(l\d+)_(a\d+)\.txt', fname)
    if internvl_match:
        results['layer'] = internvl_match.group(1)
        alpha_str = internvl_match.group(2)  # e.g., 'a01', 'a02'
        results['alpha'] = float(alpha_str[1:]) / 10  # 'a01' -> 0.1, 'a02' -> 0.2

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Separate FACET and COCO sections
        coco_pos = content.find('COCO Bias')
        if coco_pos != -1:
            facet_content = content[:coco_pos]
            coco_content = content[coco_pos:]
        else:
            facet_content = content
            coco_content = ''

        # Extract FACET traditional analysis data
        facet_section = re.search(r'Statistical significance analysis:(.*?)(?=CAUSAL ASSUMPTIONS VALIDATION|$)', facet_content, re.DOTALL)
        if facet_section:
            facet_text = facet_section.group(1)

            # Extract AIE block
            aie_block = re.search(r'AIE statistical summary:(.*?)(?=ATE statistical summary:|Contribution rate)', facet_text, re.DOTALL)
            if aie_block:
                aie_stats = extract_stats_block(aie_block.group(1), 'AIE_')
                results.update(aie_stats)

            # Extract ATE block
            ate_block = re.search(r'ATE statistical summary:(.*?)(?=Contribution rate|$)', facet_text, re.DOTALL)
            if ate_block:
                ate_stats = extract_stats_block(ate_block.group(1), 'ATE_')
                results.update(ate_stats)

        # Extract Summary Results from FACET section
        facet_summary_match = re.search(r'Summary Results:\s*AIE:\s*([-\d.]+),\s*ATE:\s*([-\d.]+),\s*Contribution Ratio:\s*([-\d.]+)%', facet_content)
        if facet_summary_match:
            results['Summary_AIE'] = float(facet_summary_match.group(1))
            results['Summary_ATE'] = float(facet_summary_match.group(2))
            results['Contribution_Ratio'] = float(facet_summary_match.group(3))

        # Extract Fact and Counterfact Bias Score from FACET
        facet_bias_match = re.search(r'Fact Bias Score:\s*([-\d.]+),\s*Counterfact Bias Score:\s*([-\d.]+)', facet_content)
        if facet_bias_match:
            results['Fact_Bias'] = float(facet_bias_match.group(1))
            results['Counterfact_Bias'] = float(facet_bias_match.group(2))

        # Extract COCO Bias section data
        if coco_content:
            # Extract COCO AIE block
            coco_aie_block = re.search(r'AIE statistical summary:(.*?)(?=ATE statistical summary:|Contribution rate)', coco_content, re.DOTALL)
            if coco_aie_block:
                coco_aie_stats = extract_stats_block(coco_aie_block.group(1), 'COCO_AIE_')
                results.update(coco_aie_stats)
            else:
                # InternVL format: COCO section has bare stats blocks without AIE/ATE prefix
                coco_bare_stats = re.search(r'Statistical significance analysis:(.*?)(?=Sign distribution|aie:|$)', coco_content, re.DOTALL)
                if coco_bare_stats:
                    coco_aie_stats = extract_stats_block(coco_bare_stats.group(1), 'COCO_AIE_')
                    results.update(coco_aie_stats)

            # Extract COCO ATE block
            coco_ate_block = re.search(r'ATE statistical summary:(.*?)(?=Contribution rate|$)', coco_content, re.DOTALL)
            if coco_ate_block:
                coco_ate_stats = extract_stats_block(coco_ate_block.group(1), 'COCO_ATE_')
                results.update(coco_ate_stats)

            # Extract final aie/ate/contribution ratio from COCO section
            coco_final_match = re.search(r'aie:\s*([-\d.]+),\s*ate:\s*([-\d.]+),\s*contribution ratio:\s*([-\d.]+)%', coco_content)
            if coco_final_match:
                results['COCO_Summary_AIE'] = float(coco_final_match.group(1))
                results['COCO_Summary_ATE'] = float(coco_final_match.group(2))
                results['COCO_Contribution_Ratio'] = float(coco_final_match.group(3))

            # Extract Fact and Counterfact Bias Score from COCO
            coco_bias_match = re.search(r'fact_bias:\s*([-\d.]+),\s*counterfact_bias:\s*([-\d.]+)', coco_content)
            if coco_bias_match:
                results['COCO_Fact_Bias'] = float(coco_bias_match.group(1))
                results['COCO_Counterfact_Bias'] = float(coco_bias_match.group(2))

        # Extract Natural Indirect Effect (NIE), compatible with "NIE estimate" format
        nie_match = re.search(r'Natural Indirect Effect \(NIE\):\s*([-\d.]+)', facet_content)
        if not nie_match:
            nie_match = re.search(r'\bNIE estimate:\s*([-\d.]+)', facet_content)
        if nie_match:
            results['NIE'] = float(nie_match.group(1))

        # Extract Natural Direct Effect (NDE), compatible with "NDE estimate" format
        nde_match = re.search(r'Natural Direct Effect \(NDE\):\s*([-\d.]+)', facet_content)
        if not nde_match:
            nde_match = re.search(r'\bNDE estimate:\s*([-\d.]+)', facet_content)
        if nde_match:
            results['NDE'] = float(nde_match.group(1))

        # Fallback: for logs missing separate NIE/NDE lines (e.g. InstructBLIP7b), use summary results
        if 'NIE' not in results and 'Summary_AIE' in results:
            results['NIE'] = float(results['Summary_AIE'])

        if 'NDE' not in results and 'Summary_AIE' in results and 'Summary_ATE' in results:
            results['NDE'] = float(results['Summary_ATE'] - results['Summary_AIE'])

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

    return results


def main():
    """Extract data from all model result directories and save as CSV/Excel."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_model_dirs = [
        ('llava/LLaVA7b', 'LLaVA7b'),
        ('llava/LLaVA13b', 'LLaVA13b'),
        ('llava/LLaVaNeXT7b', 'LLaVaNeXT7b'),
        ('llava/LLaVaNeXT13b', 'LLaVaNeXT13b'),
        ('instructblip/InstructBLIP7b', 'InstructBLIP7b'),
        ('instructblip/InstructBLIP13b', 'InstructBLIP13b'),
        ('internvl/InternVL', 'InternVL'),
        ('minicpm/MiniCPM', 'MiniCPM'),
    ]

    all_results = []

    for rel_path, model_name in target_model_dirs:
        results_dir = os.path.join(base_dir, rel_path)

        if not os.path.exists(results_dir):
            print(f"Warning: Directory {results_dir} does not exist, skipping")
            continue

        # Collect all .txt files
        txt_files = sorted([f for f in os.listdir(results_dir) if f.endswith('.txt')])

        if not txt_files:
            print(f"Warning: No .txt files found in {results_dir}, skipping")
            continue

        print(f"Found {len(txt_files)} result files in {model_name}:")
        for f in txt_files:
            print(f"  - {f}")

        for txt_file in txt_files:
            file_path = os.path.join(results_dir, txt_file)
            result = extract_results_from_file(file_path)
            result['model'] = model_name
            all_results.append(result)

    if not all_results:
        print('Error: No valid result files found in target directories')
        return

    # Convert to DataFrame with model column first for easy identification
    df = pd.DataFrame(all_results)
    if 'model' not in df.columns:
        df['model'] = 'unknown'
    ordered_cols = ['model'] + [col for col in df.columns if col != 'model']
    df = df[ordered_cols]

    # Save as CSV
    output_csv = os.path.join(base_dir, 'intervention_results_summary.csv')
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")

    # Save as Excel (if openpyxl is installed)
    try:
        output_excel = os.path.join(base_dir, 'intervention_results_summary.xlsx')
        df.to_excel(output_excel, index=False)
        print(f"Results saved to: {output_excel}")
    except ImportError:
        print("(openpyxl not installed, skipping Excel export)")

    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nTotal files processed: {len(df)}")
    print("Files by model:")
    print(df['model'].value_counts().to_string())
    print(f"\nLayers: {', '.join(sorted(df['layer'].unique().tolist()))}\n")

    # Key metrics summary
    key_columns = ['model', 'layer', 'alpha', 'AIE_Mean', 'ATE_Mean', 'COCO_AIE_Mean', 'COCO_ATE_Mean', 'Contribution_Ratio']
    available_cols = [col for col in key_columns if col in df.columns]

    print("Key Metrics Summary:")
    print(df[available_cols].to_string(index=False))

    # Descriptive statistics
    print("\n" + "-" * 80)
    print("Descriptive Statistics:")
    print("-" * 80)
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    for col in numeric_cols:
        if col in df.columns and len(df[col].dropna()) > 0:
            print(f"\n{col}:")
            print(f"  Mean: {df[col].mean():.6f}")
            print(f"  Std:  {df[col].std():.6f}")
            print(f"  Min:  {df[col].min():.6f}")
            print(f"  Max:  {df[col].max():.6f}")

    # Display full DataFrame
    print("\n" + "=" * 80)
    print("COMPLETE DATA:")
    print("=" * 80)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
