# ai_hallucination.py
# Converted from AI Hallucination.ipynb (Google Colab)
#
# Before running, install dependencies:
#   pip install transformers datasets bitsandbytes accelerate
#   pip install sentence-transformers faiss-cpu scikit-learn rouge-score
#
# Usage:
#   python ai_hallucination.py

import torch
import json
import time
import numpy as np
import os
from tqdm import tqdm
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

import matplotlib.pyplot as plt

# ============================================================
# PROJECT DIRECTORY (local instead of Google Drive)
# ============================================================
PROJECT_DIR = os.path.join(os.getcwd(), "Hallucination_Research")
os.makedirs(PROJECT_DIR, exist_ok=True)
print(f"Project folder: {PROJECT_DIR}")
print("All results will be saved here")

# ============================================================
# GPU CHECK
# ============================================================
if torch.cuda.is_available():
    print(f"GPU found: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
else:
    print("WARNING: No GPU found! This will be very slow on CPU.")

print("\nAll libraries imported successfully!")

# ============================================================
# LOAD HALUEVAL DATASET
# ============================================================
print("=" * 60)
print("LOADING HALUEVAL DATASET...")
print("=" * 60)
dataset = load_dataset("pminervini/HaluEval", "qa")
NUM_SAMPLES = 5
test_data = dataset["data"].select(range(NUM_SAMPLES))
print(f"\nDataset loaded successfully!")
print(f"Total examples available: {len(dataset['data'])}")
print(f"Examples we'll use: {NUM_SAMPLES}")
print(f"\nFields in each example: {list(test_data[0].keys())}")
print(f"\n{'=' * 60}")
print("EXAMPLE ENTRY (first question):")
print(f"{'=' * 60}")
print(f"\nQUESTION:")
print(f"  {test_data[0]['question']}")
print(f"\nKNOWLEDGE (reference passage):")
print(f"  {test_data[0]['knowledge'][:300]}...")
print(f"\nRIGHT ANSWER:")
print(f"  {test_data[0]['right_answer'][:200]}...")
print(f"\nHALLUCINATED ANSWER:")
print(f"  {test_data[0]['hallucinated_answer'][:200]}...")

# ============================================================
# MODEL CONFIGURATION
# ============================================================
print("=" * 60)
print("MODEL CONFIGURATION")
print("=" * 60)
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]

USE_QUANTIZATION = True

print(f"Model: {MODEL_NAME}")
print(f"Short name: {MODEL_SHORT_NAME}")
print(f"Quantization: {'4-bit' if USE_QUANTIZATION else 'None (full precision)'}")

if USE_QUANTIZATION:
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
else:
    quantization_config = None

print(f"\nLoading tokenizer for {MODEL_SHORT_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

print(f"Loading model (this takes 3-5 minutes on first download)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16 if not USE_QUANTIZATION else None,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

MODEL_RESULTS_DIR = os.path.join(PROJECT_DIR, MODEL_SHORT_NAME)
os.makedirs(MODEL_RESULTS_DIR, exist_ok=True)

print(f"\nModel loaded successfully!")
if torch.cuda.is_available():
    print(f"GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU memory total: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
print(f"Results will be saved to: {MODEL_RESULTS_DIR}")


# ============================================================
# GENERATION FUNCTION
# ============================================================
def generate_answer(prompt, temperature=0.6, top_p=0.95, top_k=50, max_new_tokens=256):
    prompt = prompt + "\nBe concise. Give only the direct answer without showing your reasoning."

    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Handle closed <think>...</think> blocks
    if "</think>" in answer:
        after_think = answer.split("</think>")[-1].strip()
        if len(after_think) > 5:
            answer = after_think
        else:
            think_content = answer.split("<think>")[-1].split("</think>")[0].strip()
            sentences = [s.strip() for s in think_content.split(".") if len(s.strip()) > 10]
            if sentences:
                answer = ". ".join(sentences[-3:]) + "."
            else:
                answer = think_content[-500:]

    # Handle unclosed <think> tag
    elif "<think>" in answer:
        think_content = answer.split("<think>")[-1].strip()
        sentences = [s.strip() for s in think_content.split(".") if len(s.strip()) > 10]
        if sentences:
            answer = ". ".join(sentences[-3:]) + "."
        else:
            answer = think_content[-500:]

    answer = answer.replace("<think>", "").replace("</think>", "").strip()
    return answer


# ============================================================
# METHOD 1: BASELINE
# ============================================================
def baseline_method(question):
    """Baseline: Give the model just the question, nothing else."""
    prompt = (
        f"Answer the following question concisely and factually.\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return generate_answer(prompt)


# ============================================================
# METHOD 2: RAG (Retrieval-Augmented Generation)
# ============================================================
def rag_method(question, knowledge):
    """RAG: Give the model the question PLUS a reference passage."""
    prompt = (
        f"You are given a reference passage and a question. "
        f"Use the information in the passage as your primary source "
        f"to answer the question. Give a concise, factual answer.\n\n"
        f"Reference Passage: {knowledge}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return generate_answer(prompt)


# ============================================================
# METHOD 3: CONSTRAINED DECODING
# ============================================================
def constrained_decoding_method(question):
    """Constrained Decoding: Tighter generation parameters."""
    prompt = (
        f"Answer the following question concisely and factually.\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return generate_answer(
        prompt,
        temperature=0.1,
        top_k=5,
        top_p=0.3,
    )


# ============================================================
# METHOD 4: SELF-VERIFICATION
# ============================================================
def self_verification_method(question):
    """
    Self-Verification: Generate an answer, then ask the model
    to check whether its own answer is factually correct.
    """
    initial_prompt = (
        f"Answer the following question concisely and factually.\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    initial_answer = generate_answer(initial_prompt)

    verification_prompt = (
        f"You are a fact-checker. Evaluate whether the following "
        f"answer is factually correct for the given question. "
        f"Respond with ONLY 'CORRECT' or 'INCORRECT' followed by "
        f"a brief explanation.\n\n"
        f"Question: {question}\n"
        f"Answer: {initial_answer}\n\n"
        f"Verification:"
    )
    verification = generate_answer(verification_prompt)

    is_verified = (
        "CORRECT" in verification.upper()
        and "INCORRECT" not in verification.upper()
    )

    return initial_answer, verification, is_verified


print("All 4 reduction methods defined!")
print()
print("Methods available:")
print("  1. baseline_method(question)")
print("  2. rag_method(question, knowledge)")
print("  3. constrained_decoding_method(question)")
print("  4. self_verification_method(question)")

# ============================================================
# QUICK TEST: All methods on question #1
# ============================================================
print("=" * 60)
print("QUICK TEST: Running all methods on question #1")
print("=" * 60)

test_question = test_data[0]["question"]
test_knowledge = test_data[0]["knowledge"]
test_right_answer = test_data[0]["right_answer"]
test_hallucinated = test_data[0]["hallucinated_answer"]

print(f"\nQuestion: {test_question}")
print(f"\nRight answer: {test_right_answer}")
print(f"\nHallucinated answer: {test_hallucinated}")

print(f"\n{'=' * 40}")
print("Testing BASELINE...")
print(f"{'=' * 40}")
baseline_answer = baseline_method(test_question)
print(f"Baseline answer: {baseline_answer}")

print(f"\n{'=' * 40}")
print("Testing RAG...")
print(f"{'=' * 40}")
rag_answer = rag_method(test_question, test_knowledge)
print(f"RAG answer: {rag_answer}")

print(f"\n{'=' * 40}")
print("Testing CONSTRAINED DECODING...")
print(f"{'=' * 40}")
constrained_answer = constrained_decoding_method(test_question)
print(f"Constrained answer: {constrained_answer}")

print(f"\n{'=' * 40}")
print("Testing SELF-VERIFICATION...")
print(f"{'=' * 40}")
sv_answer, sv_verification, sv_is_verified = self_verification_method(test_question)
print(f"Initial answer: {sv_answer}")
print(f"Verification: {sv_verification}")
print(f"Model says correct: {sv_is_verified}")

print(f"\n{'=' * 60}")
print("SUMMARY: All answers for question #1")
print(f"{'=' * 60}")
print(f"\nQuestion:      {test_question}")
print(f"Correct:       {test_right_answer}")
print(f"Hallucinated:  {test_hallucinated}")
print(f"\nBaseline:      {baseline_answer[:200]}")
print(f"RAG:           {rag_answer[:200]}")
print(f"Constrained:   {constrained_answer[:200]}")
print(f"Self-Verify:   {sv_answer[:200]}")

print(f"\nQuick test complete!")


# ============================================================
# LOAD JUDGE MODEL (Qwen)
# ============================================================
print("=" * 60)
print("LOADING JUDGE MODEL (Qwen)...")
print("This is a separate model used ONLY for evaluation.")
print("=" * 60)

JUDGE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading judge tokenizer...")
judge_tokenizer = AutoTokenizer.from_pretrained(
    JUDGE_MODEL_NAME,
    trust_remote_code=True
)

print("Loading judge model...")
judge_model = AutoModelForCausalLM.from_pretrained(
    JUDGE_MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)

if judge_tokenizer.pad_token is None:
    judge_tokenizer.pad_token = judge_tokenizer.eos_token

print(f"\nJudge model loaded!")
if torch.cuda.is_available():
    print(f"Total GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU memory total: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")


def judge_answer(question, generated_answer, correct_answer):
    """
    Use Qwen 1.5B to judge whether the generated answer is correct.
    """
    prompt = (
        f"You are a factual evaluator. The Generated Answer may contain "
        f"reasoning, thinking, or extra details. Ignore the reasoning process "
        f"and focus ONLY on the final conclusion or factual claim.\n\n"
        f"IMPORTANT RULES:\n"
        f"- Synonyms ARE correct (ethanol = alcohol, NYC = New York City)\n"
        f"- More specific answers ARE correct (ethanol is a type of alcohol)\n"
        f"- Rephrasings ARE correct (Delhi = New Delhi)\n"
        f"- If the correct fact appears ANYWHERE in the answer, it is CORRECT\n"
        f"- ONLY say INCORRECT if the core fact is wrong or missing\n\n"
        f"Question: {question}\n"
        f"Correct Answer: {correct_answer}\n"
        f"Generated Answer: {generated_answer}\n\n"
        f"Respond with ONLY one word: CORRECT or INCORRECT"
    )

    messages = [{"role": "user", "content": prompt}]
    input_text = judge_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = judge_tokenizer(input_text, return_tensors="pt").to(judge_model.device)

    with torch.no_grad():
        outputs = judge_model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.1,
            do_sample=True,
            pad_token_id=judge_tokenizer.pad_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    judgment = judge_tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    is_correct = (
        "CORRECT" in judgment.upper()
        and "INCORRECT" not in judgment.upper()
    )

    return {
        "is_correct": is_correct,
        "judge_explanation": judgment,
    }


def evaluate_answer(generated_answer, question, right_answer, hallucinated_answer):
    """Send DeepSeek's answer to the judge for evaluation."""
    judgment = judge_answer(question, generated_answer, right_answer)

    return {
        "answer": generated_answer,
        "is_correct": judgment["is_correct"],
        "judge_explanation": judgment["judge_explanation"],
    }


# --- Quick judge test ---
print("\n" + "=" * 60)
print("TESTING THE JUDGE ON TWO EXAMPLES")
print("=" * 60)

test1 = judge_answer(
    "Which magazine was started first?",
    "Arthur's Magazine was started first.",
    "Arthur's Magazine"
)
print(f"\nTest 1 - Correct answer given:")
print(f"  Generated: 'Arthur's Magazine was started first.'")
print(f"  Correct:   'Arthur's Magazine'")
print(f"  Judge says: {'CORRECT' if test1['is_correct'] else 'INCORRECT'}")
print(f"  Raw output: {test1['judge_explanation']}")

test2 = judge_answer(
    "Which magazine was started first?",
    "First for Women was the first magazine.",
    "Arthur's Magazine"
)
print(f"\nTest 2 - Wrong answer given:")
print(f"  Generated: 'First for Women was the first magazine.'")
print(f"  Correct:   'Arthur's Magazine'")
print(f"  Judge says: {'CORRECT' if test2['is_correct'] else 'INCORRECT'}")
print(f"  Raw output: {test2['judge_explanation']}")

test3 = judge_answer(
    "Cadmium Chloride is soluble in what?",
    "Cadmium chloride is slightly soluble in ethanol.",
    "alcohol"
)
print(f"\nTest 3 - Synonym test:")
print(f"  Generated: 'Cadmium chloride is slightly soluble in ethanol.'")
print(f"  Correct:   'alcohol'")
print(f"  Judge says: {'CORRECT' if test3['is_correct'] else 'INCORRECT'}")
print(f"  Raw output: {test3['judge_explanation']}")

print("\nJudge evaluation ready!")


# ============================================================
# FULL EXPERIMENT
# ============================================================
print("=" * 60)
print(f"RUNNING EXPERIMENT: {NUM_SAMPLES} questions x 4 methods")
print(f"Model: {MODEL_SHORT_NAME}")
print(f"Judge: Qwen2.5-1.5B-Instruct")
print(f"Estimated time: ~{NUM_SAMPLES * 2} minutes")
print("=" * 60)

all_results = {
    "baseline": [],
    "rag": [],
    "constrained": [],
    "self_verify": [],
}

timing = {
    "baseline": 0,
    "rag": 0,
    "constrained": 0,
    "self_verify": 0,
}

for i, example in enumerate(tqdm(test_data, desc="Processing questions")):

    question = example["question"]
    knowledge = example["knowledge"]
    right_answer = example["right_answer"]
    hallucinated_answer = example["hallucinated_answer"]

    print(f"\n{'=' * 50}")
    print(f"Question {i+1}/{NUM_SAMPLES}: {question[:80]}...")
    print(f"Correct answer: {right_answer[:80]}")
    print(f"{'=' * 50}")

    # --- Method 1: Baseline ---
    print("  Running baseline...", end=" ")
    start = time.time()
    baseline_answer = baseline_method(question)
    timing["baseline"] += time.time() - start

    baseline_eval = evaluate_answer(baseline_answer, question, right_answer, hallucinated_answer)
    baseline_eval["full_answer"] = baseline_answer
    all_results["baseline"].append(baseline_eval)
    print(f"{'Correct' if baseline_eval['is_correct'] else 'Hallucinated'}")

    # --- Method 2: RAG ---
    print("  Running RAG...", end=" ")
    start = time.time()
    rag_answer = rag_method(question, knowledge)
    timing["rag"] += time.time() - start

    rag_eval = evaluate_answer(rag_answer, question, right_answer, hallucinated_answer)
    rag_eval["full_answer"] = rag_answer
    all_results["rag"].append(rag_eval)
    print(f"{'Correct' if rag_eval['is_correct'] else 'Hallucinated'}")

    # --- Method 3: Constrained Decoding ---
    print("  Running constrained...", end=" ")
    start = time.time()
    constrained_answer = constrained_decoding_method(question)
    timing["constrained"] += time.time() - start

    constrained_eval = evaluate_answer(constrained_answer, question, right_answer, hallucinated_answer)
    constrained_eval["full_answer"] = constrained_answer
    all_results["constrained"].append(constrained_eval)
    print(f"{'Correct' if constrained_eval['is_correct'] else 'Hallucinated'}")

    # --- Method 4: Self-Verification ---
    print("  Running self-verify...", end=" ")
    start = time.time()
    sv_answer, sv_verification, sv_is_verified = self_verification_method(question)
    timing["self_verify"] += time.time() - start

    sv_eval = evaluate_answer(sv_answer, question, right_answer, hallucinated_answer)
    sv_eval["full_answer"] = sv_answer
    sv_eval["verification"] = sv_verification
    sv_eval["model_says_correct"] = sv_is_verified
    all_results["self_verify"].append(sv_eval)
    print(f"{'Correct' if sv_eval['is_correct'] else 'Hallucinated'}")

    # --- Save after every question ---
    save_path = os.path.join(MODEL_RESULTS_DIR, "experiment_results.json")
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

print(f"\n{'=' * 60}")
print("EXPERIMENT COMPLETE!")
print(f"Results saved to: {MODEL_RESULTS_DIR}")
print(f"{'=' * 60}")


# ============================================================
# RESULTS SUMMARY
# ============================================================
print("=" * 60)
print("EXPERIMENT RESULTS SUMMARY")
print(f"Model: {MODEL_SHORT_NAME}")
print(f"Dataset: HaluEval QA ({NUM_SAMPLES} questions)")
print(f"Judge: Qwen2.5-1.5B-Instruct")
print("=" * 60)

final_summary = {}

for method in all_results:
    results = all_results[method]
    correct = sum(1 for r in results if r["is_correct"])
    total = len(results)
    accuracy = correct / total
    hallucination_rate = 1 - accuracy
    avg_time = timing[method] / total

    final_summary[method] = {
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "hallucination_rate": hallucination_rate,
        "avg_time": avg_time,
    }

print(f"\n{'Method':<22} {'Correct':>8} {'Accuracy':>10} {'Halluc Rate':>12} {'Avg Time':>10}")
print("-" * 64)
for method, stats in final_summary.items():
    print(
        f"{method:<22} "
        f"{stats['correct']}/{stats['total']:>5} "
        f"{stats['accuracy']*100:>9.1f}% "
        f"{stats['hallucination_rate']*100:>11.1f}% "
        f"{stats['avg_time']:>9.1f}s"
    )

# Detailed breakdown
print(f"\n\n{'=' * 60}")
print("DETAILED INSPECTION (Verify the judge's decisions)")
print(f"{'=' * 60}")

for i in range(NUM_SAMPLES):
    print(f"\n{'#' * 60}")
    print(f"QUESTION {i+1}: {test_data[i]['question']}")
    print(f"CORRECT ANSWER: {test_data[i]['right_answer']}")
    print(f"HALLUCINATED ANSWER: {test_data[i]['hallucinated_answer'][:100]}")
    print(f"{'#' * 60}")

    for method in all_results:
        result = all_results[method][i]
        status = "CORRECT" if result["is_correct"] else "HALLUCINATED"

        print(f"\n  [{status}] {method.upper()}")
        full_ans = result.get('answer', result.get('full_answer', 'N/A'))
        if len(full_ans) > 300:
            print(f"  DeepSeek said:  ...{full_ans[-300:]}")
        else:
            print(f"  DeepSeek said:  {full_ans}")

        judge_exp = result.get('judge_explanation', 'N/A')
        if len(judge_exp) > 200:
            print(f"  Judge said:     ...{judge_exp[-200:]}")
        else:
            print(f"  Judge said:     {judge_exp}")

        if method == "self_verify" and "model_says_correct" in result:
            sv_status = "Yes" if result["model_says_correct"] else "No"
            print(f"  Self-verified:  {sv_status}")

# Save final summary
save_path = os.path.join(MODEL_RESULTS_DIR, "final_summary.json")
with open(save_path, "w") as f:
    json.dump(final_summary, f, indent=2)

print(f"\n\n{'=' * 60}")
print(f"Summary saved to: {save_path}")
print(f"{'=' * 60}")