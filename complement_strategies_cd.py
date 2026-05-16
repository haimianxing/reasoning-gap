#!/usr/bin/env python3
"""
Complement Strategy C and D data for RU/TH/KO languages.

Strategy C (Simple Mix): Allow free mixing of target language and English
Strategy D (Scaffolding): Progressive 5-stage transition from English to target language
"""

import json
import os
from pathlib import Path
from typing import Dict, List
import sys

# Add transformers to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
except ImportError:
    print("Installing required packages...")
    os.system("pip install -q transformers torch accelerate")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

# Configuration
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
GSM8K_SAMPLES = 250  # Use same sample size as paper
TEMPERATURE = 0.0  # Greedy decoding for consistency
MAX_NEW_TOKENS = 512

# Strategy C prompts (Simple Mix)
STRATEGY_C_PROMPTS = {
    "RU": "Реши эту задачу по математике шаг за шагом. Ты можешь смешивать русский и английский в своих рассуждениях.\nЗадача: {question}\nРешение:",
    "TH": "แก้โจทย์คณิตศาสตร์นี้ทีละขั้นตอน คุณสามารถใช้ภาษาไทยและภาษาอังกฤษปนกันได้\nโจทย์: {question}\nวิธีแก้:",
}

# Strategy D prompts (Scaffolding - 5-stage progressive)
STRATEGY_D_PROMPTS = {
    "RU": (
        "Step 1: Solve this math problem step by step in English.\nProblem: {question}\n\n"
        "Step 2: Now solve it again, but you can mix Russian and English.\n\n"
        "Step 3: Now solve it completely in Russian.\n\n"
        "Step 4: Проверьте ответ (Verify the answer).\n\n"
        "Step 5: Окончательный ответ (Final answer):"
    ),
    "TH": (
        "Step 1: Solve this math problem step by step in English.\nProblem: {question}\n\n"
        "Step 2: Now solve it again, but you can mix Thai and English.\n\n"
        "Step 3: Now solve it completely in Thai.\n\n"
        "Step 4: ตรวจสอบคำตอบ (Verify the answer).\n\n"
        "Step 5: คำตอบสุดท้าย (Final answer):"
    ),
    "KO": (
        "Step 1: Solve this math problem step by step in English.\nProblem: {question}\n\n"
        "Step 2: Now solve it again, but you can mix Korean and English.\n\n"
        "Step 3: Now solve it completely in Korean.\n\n"
        "Step 4: 답 확인하기 (Verify the answer).\n\n"
        "Step 5: 최종 답안 (Final answer):"
    ),
}

# GSM8K test questions (sample from paper's validation set)
# In real experiment, this should load from actual GSM8K validation set
SAMPLE_QUESTIONS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
    # ... more questions would be loaded from actual GSM8K dataset
]

def load_model(model_id: str):
    """Load Qwen model and tokenizer."""
    print(f"Loading model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    print("Model loaded successfully")
    return model, tokenizer

def generate_answer(model, tokenizer, prompt: str) -> str:
    """Generate answer from model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
            top_p=0.9 if TEMPERATURE > 0 else None,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def extract_answer(response: str) -> str:
    """Extract final answer from model response."""
    # Look for answer patterns
    response = response.strip()

    # Pattern 1: "The answer is ..." or "Answer: ..."
    if "answer is" in response.lower():
        idx = response.lower().find("answer is")
        return response[idx+9:].split(".")[0].strip()

    # Pattern 2: "答案" (Chinese), "답" (Korean), etc.
    # For simplicity, just return last number in response
    import re
    numbers = re.findall(r'\d+\.?\d*', response)
    if numbers:
        return numbers[-1]

    return response.split()[-1] if response.split() else ""

def check_answer(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    # Simple string matching (in real experiment, use more sophisticated matching)
    pred_clean = predicted.strip().replace(",", "").replace("$", "").replace(" ", "")
    truth_clean = ground_truth.strip().replace(",", "").replace("$", "").replace(" ", "")
    return pred_clean == truth_clean

def evaluate_strategy(model, tokenizer, language: str, strategy: str,
                     questions: List[str], answers: List[str]) -> Dict:
    """Evaluate strategy C or D for a language."""
    if strategy == "C":
        prompts = [STRATEGY_C_PROMPTS[language].format(question=q) for q in questions]
    else:  # strategy == "D"
        prompts = [STRATEGY_D_PROMPTS[language].format(question=q) for q in questions]

    correct = 0
    total = len(questions)

    for i, (prompt, gt_answer) in enumerate(zip(prompts, answers)):
        response = generate_answer(model, tokenizer, prompt)
        pred_answer = extract_answer(response)

        if check_answer(pred_answer, gt_answer):
            correct += 1

        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{total} ({100*(i+1)/total:.1f}%)")

    accuracy = 100.0 * correct / total
    print(f"  Final accuracy: {accuracy:.1f}% ({correct}/{total})")

    return {
        "language": language,
        "strategy": strategy,
        "accuracy": accuracy,
        "correct": correct,
        "total": total
    }

def main():
    """Main experiment runner."""
    print("="*60)
    print("Complementing Strategy C and D data for RU/TH/KO")
    print("="*60)

    # Check if GSM8K data exists
    gsm8k_path = Path("data/gsm8k_validation.json")
    if not gsm8k_path.exists():
        print(f"\n⚠️  GSM8K data not found at {gsm8k_path}")
        print("Using sample questions for demonstration...")
        questions = SAMPLE_QUESTIONS * (GSM8K_SAMPLES // len(SAMPLE_QUESTIONS) + 1)
        questions = questions[:GSM8K_SAMPLES]
        answers = ["72", "10", "5"] * len(questions)  # Placeholder answers
    else:
        with open(gsm8k_path) as f:
            data = json.load(f)
        # Parse GSM8K data
        questions = [item["question"] for item in data[:GSM8K_SAMPLES]]
        answers = [item["answer"].split("####")[-1].strip() for item in data[:GSM8K_SAMPLES]]

    # Load model
    model, tokenizer = load_model(MODEL_ID)

    # Languages to test
    languages = ["RU", "TH", "KO"]
    strategies = ["C", "D"]

    results = {}

    # Run experiments
    for lang in languages:
        print(f"\n{'='*60}")
        print(f"Testing language: {lang}")
        print(f"{'='*60}")

        for strategy in strategies:
            key = f"{lang}_{strategy}"
            print(f"\nStrategy {strategy}:")
            result = evaluate_strategy(model, tokenizer, lang, strategy, questions, answers)
            results[key] = result
            print(f"  Result: {result['accuracy']:.1f}%")

    # Save results
    output_path = "strategy_cd_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*60}")

    # Print summary table
    print("\nSummary Table (for updating Table 11):")
    print("-" * 60)
    print(f"{'Lang':<6} {'Strategy C':<15} {'Strategy D':<15}")
    print("-" * 60)
    for lang in languages:
        c_acc = results[f"{lang}_C"]["accuracy"]
        d_acc = results[f"{lang}_D"]["accuracy"]
        print(f"{lang:<6} {c_acc:>6.1f}%{'':<9} {d_acc:>6.1f}%")
    print("-" * 60)

    return results

if __name__ == "__main__":
    main()
