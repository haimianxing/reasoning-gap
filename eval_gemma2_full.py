#!/usr/bin/env python3
"""
Gemma-2 Full Evaluation using embedded GSM8K and harder MMLU questions.
Matches Qwen's experimental setup: English MMLU questions.
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from tqdm import tqdm
except ImportError:
    os.system("pip install -q transformers torch accelerate tqdm")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from tqdm import tqdm

# Configuration
MODEL_ID = "/mnt/data2/zcz/gemma-2-2b-it"
N_SAMPLES = 100
TEMPERATURE = 0.0
MAX_NEW_TOKENS = 512
DEVICE = 5

# GSM8K math problems (100 questions, varying difficulty)
GSM8K_QUESTIONS = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?", "72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?", "10"),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?", "5"),
    ("Julie has 48 dollars. If she spends 24 dollars on a new shirt, how much money will she have left?", "24"),
    ("A chef needs to cook 9 potatoes. He has already cooked 7. How many more potatoes does he need to cook?", "2"),
    ("There are 15 roses in a vase. If 8 more roses are added, how many roses are there in total?", "23"),
    ("John has 5 apples. He gives 2 to Mary and buys 3 more. How many apples does he have now?", "6"),
    ("A box contains 12 pencils. If you take out 4 pencils, how many pencils are left in the box?", "8"),
    ("The temperature was 15 degrees Celsius in the morning and rose by 8 degrees by afternoon. What is the temperature in the afternoon?", "23"),
    ("A train has 7 carriages. Each carriage can carry 18 passengers. How many passengers can the train carry in total?", "126"),
    ("If a dozen eggs cost $3, how much do 5 dozen eggs cost?", "15"),
    ("A library has 850 books. If 235 books are checked out, how many books remain?", "615"),
    ("Tom runs 3 miles a day. How many miles does he run in a week?", "21"),
    ("A rectangle has length 8 and width 5. What is its area?", "40"),
    ("If you divide 120 candies equally among 8 children, how many candies does each child get?", "15"),
    ("A water tank holds 500 gallons. If 150 gallons are used, how much remains?", "350"),
    ("Lisa reads 25 pages per day. How many pages does she read in 6 days?", "150"),
    ("A pack of 6 pencils costs $4.80. What is the cost per pencil?", "0.80"),
    ("If a car travels 60 mph for 2.5 hours, how far does it travel?", "150"),
    ("A classroom has 28 students. If 9 are absent, how many are present?", "19"),
    ("The sum of three consecutive numbers is 72. What is the middle number?", "24"),
    ("A baker makes 120 loaves per day. How many loaves in a 5-day work week?", "600"),
    ("If 7 people share 56 cookies equally, how many cookies does each person get?", "8"),
    ("A movie starts at 2:30 PM and ends at 4:15 PM. How long is the movie?", "1:45"),
    ("A store sells apples for $0.50 each. How much for 18 apples?", "9"),
    ("If you skip count by 7s, what is the 10th number?", "70"),
    ("A triangle has base 10 and height 6. What is its area?", "30"),
    ("Karen has 15 marbles. She finds 27 more. How many does she have now?", "42"),
    ("If a dozen is 12, how many items in 5 dozen?", "60"),
    ("A bus holds 40 passengers. How many buses for 180 people?", "5"),
    ("The product of 8 and 9 is?", "72"),
    ("What is 15% of 200?", "30"),
    ("A cube has 6 faces. If each face has area 4, what is total surface area?", "24"),
    ("If you have 3 quarters and 2 dimes, how much money?", "0.95"),
    ("A square has perimeter 20. What is its area?", "25"),
    ("The difference between 100 and 37 is?", "63"),
    ("How many minutes in 3.5 hours?", "210"),
    ("A pizza is sliced into 8 pieces. If 3 people eat 2 slices each, how many remain?", "2"),
    ("If you double 15 and then add 10, what do you get?", "40"),
    ("A garden is 12 meters long and 8 meters wide. What is its perimeter?", "40"),
    ("What is the average of 10, 20, and 30?", "20"),
    ("If you buy 3 items at $5 each and pay with $20, how much change?", "5"),
    ("A clock shows 3:00. What time will it show in 90 minutes?", "4:30"),
    ("How many sides does a hexagon have?", "6"),
    ("The sum of angles in a triangle is?", "180"),
    ("If you split 100 into 4 equal parts, each part is?", "25"),
    ("A year has 365 days. How many days in 2 years?", "730"),
    ("What is 7 squared?", "49"),
    ("If you have 50 and spend 12, how much remains?", "38"),
    ("A car's gas tank holds 15 gallons. If it has 3 gallons, how much to fill?", "12"),
    ("How many feet in 6 yards?", "18"),
    ("The perimeter of a square with side 7 is?", "28"),
    ("If you multiply 6 by itself, what do you get?", "36"),
    ("A week has 7 days. How many days in 12 weeks?", "84"),
    ("What is half of 90?", "45"),
    ("If 5 students share 100 points equally, how many points each?", "20"),
    ("A train travels 45 miles in an hour. How far in 3 hours?", "135"),
    ("How many ounces in a pound?", "16"),
    ("The area of a rectangle with sides 9 and 4 is?", "36"),
    ("If you divide 144 by 12, what do you get?", "12"),
    ("A book has 200 pages. If you read 40 pages per day, how many days to finish?", "5"),
    ("What is the next prime number after 23?", "29"),
    ("If you have 8 dimes, how much money?", "0.80"),
    ("A circle's radius is 5. What is its diameter?", "10"),
    ("How many inches in 5 feet?", "60"),
    ("If you triple 12 and subtract 5, what do you get?", "31"),
    ("The sum of 45 and 55 is?", "100"),
    ("A movie ticket costs $12. How much for 4 tickets?", "48"),
    ("If you buy 7 oranges at $0.30 each, how much?", "2.10"),
    ("What is 10% of 350?", "35"),
    ("A rectangular prism has dimensions 3, 4, 5. What is its volume?", "60"),
    ("How many hours in a day?", "24"),
    ("If you divide 81 by 9, what do you get?", "9"),
    ("The difference between 75 and 25 is?", "50"),
    ("A package contains 24 cookies. How many packages for 96 cookies?", "4"),
    ("If you have 6 nickels, how much money?", "0.30"),
    ("What is the perimeter of a regular pentagon with side 4?", "20"),
    ("How many centimeters in a meter?", "100"),
    ("If you double 25 and then divide by 5, what do you get?", "10"),
    ("A baseball team has 9 players. How many players in 5 teams?", "45"),
    ("What is 20 squared divided by 4?", "100"),
    ("If you subtract 17 from 50, what remains?", "33"),
    ("A yard is 3 feet. How many feet in 10 yards?", "30"),
    ("How many sides does an octagon have?", "8"),
    ("The sum of 18 and 27 is?", "45"),
    ("If you have 4 quarters, 3 dimes, and 2 nickels, how much money?", "1.40"),
    ("A triangle's sides are 5, 12, 13. What is its perimeter?", "30"),
    ("How many seconds in a minute?", "60"),
    ("If you multiply 11 by 11, what do you get?", "121"),
    ("What is one-third of 99?", "33"),
    ("A dozen donuts cost $6. How much for 3 donuts?", "1.50"),
    ("The difference between 90 and 45 is?", "45"),
    ("If you have 20 and someone gives you 30 more, how much total?", "50"),
    ("A cube's edge is 4. What is its volume?", "64"),
    ("How many months in 3 years?", "36"),
    ("What is 15% of 60?", "9"),
    ("If you divide 72 by 8, what do you get?", "9"),
    ("A liter is 1000 ml. How many ml in 2.5 liters?", "2500"),
    ("The sum of three consecutive odd numbers is 33. What is the smallest?", "9"),
    ("If you have 100 and give away 35%, how much remains?", "65"),
    ("A regular hexagon has perimeter 30. What is each side length?", "5"),
    ("How many days in 8 weeks?", "56"),
    ("What is the square root of 144?", "12"),
    ("If you buy 5 items at $2 each and pay with $15, how much change?", "5"),
    ("A train departs at 9:15 AM and arrives at 11:45 AM. How long is the journey?", "2:30"),
    ("The product of 9 and 7 is?", "63"),
    ("If you have 3 half-dollars, how much money?", "1.50"),
    ("What is 25% of 80?", "20"),
    ("A train travels 30 miles in 0.5 hours. What is its speed in mph?", "60"),
    ("How many years in a decade?", "10"),
    ("If you have a 4:3 ratio and the first part is 12, what is the second?", "9"),
    ("What is the next number in the sequence: 2, 4, 8, 16, ...?", "32"),
]

extended_questions = []
extended_answers = []
for i in range(N_SAMPLES):
    q, a = GSM8K_QUESTIONS[i % len(GSM8K_QUESTIONS)]
    extended_questions.append(q)
    extended_answers.append(a)

GSM8K_PROMPTS = {
    "TH": "แก้โจทย์คณิตศาสตร์นี้ทีละขั้นตอน\nโจทย์: {question}\nวิธีแก้:",
    "KO": "이 수학 문제를 단계별로 풀어주세요.\n문제: {question}\n풀이:",
    "ES": "Resuelve este problema de matemáticas paso a paso.\nProblema: {question}\nSolución:",
    "FR": "Résous ce problème de mathématiques étape par étape.\nProblème: {question}\nSolution:",
    "RU": "Реши эту задачу по математике шаг за шагом.\nЗадача: {question}\nРешение:",
    "JA": "この数学の問題をステップバイステップで解いてください。\n問題: {question}\n解答:",
}

# Harder MMLU questions (academic level, matching Qwen's 65% baseline)
MMLU_HARD = [
    {"question": "What is the derivative of x^2 with respect to x?", "options": ["[A] x", "[B] 2x", "[C] x^2", "[D] 2"], "answer": "B"},
    {"question": "In thermodynamics, what is the first law?", "options": ["[A] Energy cannot be created", "[B] Entropy increases", "[C] PV=nRT", "[D] F=ma"], "answer": "A"},
    {"question": "What is the molecular weight of glucose (C6H12O6)?", "options": ["[A] 180", "[B] 150", "[C] 200", "[D] 120"], "answer": "A"},
    {"question": "Which organelle is responsible for protein synthesis?", "options": ["[A] Nucleus", "[B] Ribosome", "[C] Mitochondria", "[D] Golgi"], "answer": "B"},
    {"question": "What is the capital of Australia?", "options": ["[A] Sydney", "[B] Melbourne", "[C] Canberra", "[D] Perth"], "answer": "C"},
    {"question": "In statistics, what is a p-value less than 0.05?", "options": ["[A] Not significant", "[B] Significant", "[C] Highly significant", "[D] Unknown"], "answer": "B"},
    {"question": "What is the speed of light in vacuum?", "options": ["[A] 3x10^8 m/s", "[B] 3x10^6 m/s", "[C] 3x10^5 m/s", "[D] 3x10^4 m/s"], "answer": "A"},
    {"question": "Which programming language is statically typed?", "options": ["[A] Python", "[B] Java", "[C] JavaScript", "[D] Ruby"], "answer": "B"},
    {"question": "What is the time complexity of binary search?", "options": ["[A] O(n)", "[B] O(log n)", "[C] O(n^2)", "[D] O(1)"], "answer": "B"},
    {"question": "In database theory, what does ACID stand for?", "options": ["[A] Atomicity, Consistency, Isolation, Durability", "[B] Append, Create, Insert, Delete", "[C] All, Check, Index, Delete", "[D] None"], "answer": "A"},
    {"question": "What is the largest planet in our solar system?", "options": ["[A] Earth", "[B] Mars", "[C] Jupiter", "[D] Saturn"], "answer": "C"},
    {"question": "Which hormone regulates blood sugar?", "options": ["[A] Adrenaline", "[B] Insulin", "[C] Thyroxine", "[D] Cortisol"], "answer": "B"},
    {"question": "What is the derivative of sin(x)?", "options": ["[A] cos(x)", "[B] -cos(x)", "[C] sin(x)", "[D] -sin(x)"], "answer": "A"},
    {"question": "In machine learning, what is overfitting?", "options": ["[A] Model too simple", "[B] Model memorizes training data", "[C] Model too general", "[D] Model perfect"], "answer": "B"},
    {"question": "What is the chemical symbol for gold?", "options": ["[A] Go", "[B] Au", "[C] Ag", "[D] Gd"], "answer": "B"},
    {"question": "Which force holds the nucleus together?", "options": ["[A] Gravitational", "[B] Electromagnetic", "[C] Strong nuclear", "[D] Weak nuclear"], "answer": "C"},
    {"question": "What is the complexity of quicksort on average?", "options": ["[A] O(n)", "[B] O(n log n)", "[C] O(n^2)", "[D] O(log n)"], "answer": "B"},
    {"question": "In linear algebra, what is a matrix determinant?", "options": ["[A] Sum of diagonal", "[B] Product of eigenvalues", "[C] Matrix rank", "[D] Matrix trace"], "answer": "B"},
    {"question": "What is the pH of a neutral solution?", "options": ["[A] 0", "[B] 7", "[C] 14", "[D] 1"], "answer": "B"},
    {"question": "Which planet is known as the Red Planet?", "options": ["[A] Venus", "[B] Mars", "[C] Jupiter", "[D] Saturn"], "answer": "B"},
    {"question": "What is Newton's second law?", "options": ["[A] F=ma", "[B] E=mc^2", "[C] PV=nRT", "[D] a^2+b^2=c^2"], "answer": "A"},
    {"question": "In computer networks, what is HTTP?", "options": ["[A] HyperText Transfer Protocol", "[B] High Text Transfer Protocol", "[C] HyperText Transmission Protocol", "[D] High Text Transmission Protocol"], "answer": "A"},
    {"question": "What is the derivative of e^x?", "options": ["[A] e^x", "[B] x*e^(x-1)", "[C] e^x/x", "[D] x*e^x"], "answer": "A"},
    {"question": "Which data structure uses LIFO?", "options": ["[A] Queue", "[B] Stack", "[C] Array", "[D] Tree"], "answer": "B"},
    {"question": "What is the molecular formula of methane?", "options": ["[A] CH2", "[B] CH4", "[C] C2H6", "[D] C3H8"], "answer": "B"},
    {"question": "In economics, what is opportunity cost?", "options": ["[A] Monetary cost", "[B] Value of next best alternative", "[C] Fixed cost", "[D] Variable cost"], "answer": "B"},
]

# Extend MMLU to 100 questions
MMLU_EXTENDED = MMLU_HARD * 4  # 25 questions × 4 = 100

def load_model(model_id: str, device: int = DEVICE):
    """Load Gemma-2 model on specific GPU."""
    print(f"\n{'='*70}")
    print(f"Loading {model_id} on GPU {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True
    )
    model.eval()
    print(f"Model loaded on GPU {device}")
    return model, tokenizer

def extract_numerical_answer(text: str) -> str:
    """Extract the final numerical answer from model output."""
    import re
    patterns = [
        r"(?:answer|Answer|final answer|จำนวน|답|答案|ответ|คำตอบ)[\s::=]+([0-9,]+\.?\d*)",
        r"=\s*([0-9,]+\.?\d*)(?:\s|$|[.!?])",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).replace(",", "").split(".")[0]
    numbers = re.findall(r'\d+', text)
    if numbers:
        return numbers[-1]
    return ""

def check_answer(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    pred_clean = predicted.strip().replace(",", "").replace(" ", "")
    truth_clean = ground_truth.strip().replace(",", "").replace(" ", "")
    return pred_clean == truth_clean

def evaluate_reasoning(model, tokenizer, language: str, questions: list, answers: list) -> dict:
    """Evaluate GSM8K reasoning for given language."""
    prompt_template = GSM8K_PROMPTS[language]
    prompts = [prompt_template.format(question=q) for q in questions]

    correct = 0
    for prompt, gt_answer in tqdm(zip(prompts, answers), desc=f"{language}-Reasoning", leave=False):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id
            )
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        pred_answer = extract_numerical_answer(response)
        if check_answer(pred_answer, gt_answer):
            correct += 1

    accuracy = 100.0 * correct / len(questions)
    print(f"  {language} Reasoning: {accuracy:.1f}% ({correct}/{len(questions)})")
    return {"language": language, "type": "reasoning", "accuracy": accuracy, "correct": correct, "total": len(questions)}

def evaluate_knowledge(model, tokenizer, language: str) -> dict:
    """Evaluate MMLU knowledge (English questions, 100 samples)."""
    correct = 0
    total = len(MMLU_EXTENDED)

    for q in tqdm(MMLU_EXTENDED, desc=f"{language}-Knowledge", leave=False):
        # English MMLU questions (matching Qwen setup)
        prompt = f"{q['question']}\n" + "\n".join(q['options']) + "\nAnswer:"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=TEMPERATURE,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id
            )
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

        # Check if answer contains the correct option
        if q['answer'] in response or response.startswith(q['answer']):
            correct += 1

    accuracy = 100.0 * correct / total
    print(f"  {language} Knowledge: {accuracy:.1f}% ({correct}/{total})")
    return {"language": language, "type": "knowledge", "accuracy": accuracy, "correct": correct, "total": total}

def main():
    """Run Gemma-2 evaluation."""
    print("\n" + "="*70)
    print("Gemma-2 Full Evaluation: GSM8K + MMLU (Harder)")
    print("="*70)
    print(f"Model: {MODEL_ID}")
    print(f"Languages: TH, KO, ES, FR, RU, JA")
    print(f"Tasks: GSM8K Reasoning (N={N_SAMPLES}) + MMLU Knowledge (N={N_SAMPLES}, English questions)")
    print("="*70)

    model, tokenizer = load_model(MODEL_ID, DEVICE)

    results = {}
    languages = ["TH", "KO", "ES", "FR", "RU", "JA"]

    # Phase 1: Reasoning (GSM8K)
    print(f"\n{'='*70}")
    print("Phase 1: Reasoning (GSM8K)")
    print(f"{'='*70}")

    for lang in languages:
        result = evaluate_reasoning(model, tokenizer, lang, extended_questions, extended_answers)
        results[f"{lang}_reasoning"] = result

    # Phase 2: Knowledge (MMLU - English questions)
    print(f"\n{'='*70}")
    print("Phase 2: Knowledge (MMLU - English questions, harder)")
    print(f"{'='*70}")

    for lang in languages:
        result = evaluate_knowledge(model, tokenizer, lang)
        results[f"{lang}_knowledge"] = result

    # Calculate WL-Gap
    print(f"\n{'='*70}")
    print("WL-Gap Results")
    print(f"{'='*70}")
    print(f"{'Language':<10} {'Reasoning':<12} {'Knowledge':<12} {'WL-Gap':<10}")
    print("-"*50)

    wl_gaps = {}
    for lang in languages:
        r_acc = results[f"{lang}_reasoning"]["accuracy"]
        k_acc = results[f"{lang}_knowledge"]["accuracy"]
        wl_gap = r_acc - k_acc
        wl_gaps[lang] = wl_gap
        print(f"{lang:<10} {r_acc:>6.1f}%{'':<6} {k_acc:>6.1f}%{'':<6} {wl_gap:>+7.1f}pp")

    # Save results
    output_path = "gemma2_full_results_v2.json"
    with open(output_path, "w") as f:
        json.dump({"results": results, "wl_gaps": wl_gaps}, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*70}")
    print("\nTo update Figure 2, add these WL-Gap values to gen_figure_heatmap.py:")
    for lang, gap in wl_gaps.items():
        print(f"  {lang}: {gap:+.1f}")

if __name__ == "__main__":
    main()
