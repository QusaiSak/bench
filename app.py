import time, json, os, random, re, hashlib
from datetime import datetime
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq

# Initialize Groq client - SECURITY: Move API key to environment variable
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Create a .env and export it before running.")

# Reproducibility seed
SEED = int(os.getenv("SEED", "42"))
random.seed(SEED)
np.random.seed(SEED)

client = Groq(api_key=API_KEY)

# Model configurations with rate limits (requests per minute, tokens per minute)
MODEL_CONFIGS = {
    "OSS": {
        "id": "openai/gpt-oss-120b",
        "rpm": 30,
        "tpm": 8000,
        "delay": 2.5  # 30 req/min = 2s between requests, add buffer
    },
    "Qwen": {
        "id": "qwen/qwen3-32b",
        "rpm": 60,
        "tpm": 6000,
        "delay": 1.2  # 60 req/min = 1s between requests, add buffer
    },
    "LLaMA": {
        "id": "llama-3.3-70b-versatile",
        "rpm": 30,
        "tpm": 12000,
        "delay": 2.5  # 30 req/min = 2s between requests, add buffer
    },
}

EVALUATOR_CONFIG = {
    "id": "moonshotai/kimi-k2-instruct",
    "rpm": 60,
    "tpm": 10000,
    "delay": 1.2
}

MAX_RETRIES = 3
SAVE_EVERY = 5
NUM_RUNS = int(os.getenv("NUM_RUNS", "3"))  # Multiple runs for statistical reliability

# ========== DATA ==========
os.makedirs("results/plots", exist_ok=True)
with open("prompts.json", "rb") as f:
    _prompts_bytes = f.read()
    data = json.loads(_prompts_bytes)
PROMPTS_SHA256 = hashlib.sha256(_prompts_bytes).hexdigest()

responses, evaluations = [], []

# Utilities for robust parsing

def parse_json_loose(s: str):
    if not s or not isinstance(s, str):
        return {}
    s_clean = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.MULTILINE)
    try:
        return json.loads(s_clean)
    except Exception:
        m = re.search(r"\{.*\}", s_clean, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                return {}
    return {}


def clamp_int_1_5(x):
    try:
        xi = int(float(x))
    except Exception:
        return 0
    return max(1, min(5, xi))


def safe_query(model, messages, temp=0.7, delay=2.5):
    """Query LLM with retry logic and rate limit respect."""
    for attempt in range(MAX_RETRIES):
        try:
            start_time = time.time()
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temp,
            )
            content = resp.choices[0].message.content.strip()
            elapsed = time.time() - start_time
            
            # Ensure we respect rate limits by waiting
            wait_time = max(0, delay - elapsed)
            if wait_time > 0:
                time.sleep(wait_time)
            
            return content
        except Exception as e:
            if "rate_limit" in str(e).lower() or attempt < MAX_RETRIES - 1:
                wait_time = random.uniform(15, 25) * (attempt + 1)
                print(f"⚠️ Rate limit hit for {model}, retrying in {wait_time:.1f}s...")
                time.sleep(wait_time)
            else:
                print(f"❌ Error ({model}): {e}")
                return "ERROR"
    return "FAILED"


def extract_self_eval(answer):
    """Extract self-evaluation JSON from model's answer."""
    if not answer:
        return None
    json_match = re.search(r'\{[^}]*"self_correctness"[^}]*\}', answer, re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group())
            obj["self_correctness"] = clamp_int_1_5(obj.get("self_correctness", 0))
            obj["self_clarity"] = clamp_int_1_5(obj.get("self_clarity", 0))
            obj["self_usefulness"] = clamp_int_1_5(obj.get("self_usefulness", 0))
            obj["self_reasoning"] = str(obj.get("self_reasoning", ""))[:500]
            return obj
        except Exception:
            pass
    obj = parse_json_loose(answer or "")
    if "self_correctness" in obj:
        obj["self_correctness"] = clamp_int_1_5(obj.get("self_correctness", 0))
        obj["self_clarity"] = clamp_int_1_5(obj.get("self_clarity", 0))
        obj["self_usefulness"] = clamp_int_1_5(obj.get("self_usefulness", 0))
        obj["self_reasoning"] = str(obj.get("self_reasoning", ""))[:500]
        return obj
    return None


def get_self_evaluation(model, answer, prompt, delay=2.5):
    """Ask model to self-evaluate its answer."""
    eval_prompt = f"""After answering, evaluate your own response on: 
Correctness (1-5): How factually accurate and error-free is your answer?
Clarity (1-5): How easy to understand and well-structured is your explanation?
Educational Value (1-5): How useful is this for learning and teaching the concept?

Return ONLY a JSON object with this exact format:
{{
  "self_correctness": <int 1-5>,
  "self_clarity": <int 1-5>,
  "self_usefulness": <int 1-5>,
  "self_reasoning": "<brief explanation of your ratings>"
}}

Original prompt: {prompt[:200]}...
Your answer: {answer[:500]}...
"""
    return safe_query(model, [{"role": "user", "content": eval_prompt}], temp=0.2, delay=delay)


def evaluate_response(answer, prompt):
    eval_prompt = f"""
    Evaluate this answer on:
    1. Correctness (1-5)
    2. Clarity (1-5)
    3. Educational usefulness (1-5)
    Return only JSON like:
    {{
      "correctness": <int>,
      "clarity": <int>,
      "usefulness": <int>
    }}

    PROMPT: {prompt}
    ANSWER: {answer}
    """
    return safe_query(EVALUATOR_CONFIG["id"], [{"role": "user", "content": eval_prompt}], temp=0.2, delay=EVALUATOR_CONFIG["delay"])

# ========== BENCHMARK LOOP WITH MULTIPLE RUNS ==========
run_started_at = datetime.now().isoformat()
counter = 0

print(f"🚀 Starting benchmark with {NUM_RUNS} runs per model-category-round")
print(f"📊 Total evaluations: {len(data['rounds'])} rounds × 3 categories × {len(MODEL_CONFIGS)} models × {NUM_RUNS} runs = {len(data['rounds']) * 3 * len(MODEL_CONFIGS) * NUM_RUNS}")

for run_num in range(1, NUM_RUNS + 1):
    print(f"\n{'='*60}")
    print(f"🔄 RUN {run_num}/{NUM_RUNS}")
    print(f"{'='*60}")
    
    for round_idx, round_data in enumerate(data["rounds"], 1):
        print(f"\n🔹 Round {round_idx}: {round_data.get('topic', f'Round {round_idx}')}")
        
        for category in ["explanation", "pair", "quiz"]:
            if category not in round_data:
                continue
            prompt = round_data[category]
            
            for model_name, model_config in MODEL_CONFIGS.items():
                model_id = model_config["id"]
                delay = model_config["delay"]
                
                print(f" → Run {run_num} | {model_name} ({category})")
                
                # Get model answer
                answer = safe_query(model_id, [{"role": "user", "content": prompt}], delay=delay)
                
                # Get self-evaluation
                self_eval_raw = get_self_evaluation(model_id, answer, prompt, delay=delay)
                self_eval = extract_self_eval(self_eval_raw)
                
                responses.append({
                    "run": run_num,
                    "timestamp": datetime.now().isoformat(),
                    "round": round_idx,
                    "topic": round_data.get("topic", ""),
                    "model": model_name,
                    "model_id": model_id,
                    "category": category,
                    "prompt": prompt,
                    "answer": answer,
                    "self_evaluation_raw": self_eval_raw,
                    "self_evaluation": self_eval
                })

                # Get judge evaluation
                eval_result = evaluate_response(answer, prompt)
                evaluations.append({
                    "run": run_num,
                    "model": model_name,
                    "model_id": model_id,
                    "round": round_idx,
                    "topic": round_data.get("topic", ""),
                    "category": category,
                    "judge_evaluation": eval_result,
                    "self_evaluation": self_eval
                })
                
                counter += 1
                if counter % SAVE_EVERY == 0:
                    with open("results/raw_responses.json", "w") as f:
                        json.dump(responses, f, indent=2)
                    with open("results/evaluation_scores.json", "w") as f:
                        json.dump(evaluations, f, indent=2)
                    print(f"💾 Autosaved {counter} records.")

# ========== SAVE FINAL ==========
with open("results/raw_responses.json", "w") as f:
    json.dump(responses, f, indent=2)
with open("results/evaluation_scores.json", "w") as f:
    json.dump(evaluations, f, indent=2)

# Save run config/provenance
run_config = {
    "run_started_at": run_started_at,
    "run_finished_at": datetime.now().isoformat(),
    "seed": SEED,
    "num_runs": NUM_RUNS,
    "models": MODEL_CONFIGS,
    "evaluator": EVALUATOR_CONFIG,
    "max_retries": MAX_RETRIES,
    "save_every": SAVE_EVERY,
    "prompts_sha256": PROMPTS_SHA256,
}
with open("results/run_config.json", "w") as f:
    json.dump(run_config, f, indent=2)

# ========== SUMMARY WITH AGGREGATION ==========
rows = []
for e in evaluations:
    try:
        judge_data = parse_json_loose(e.get("judge_evaluation", ""))
        self_data = e.get("self_evaluation", {}) or {}
        
        jc = clamp_int_1_5(judge_data.get("correctness", 0))
        jl = clamp_int_1_5(judge_data.get("clarity", 0))
        ju = clamp_int_1_5(judge_data.get("usefulness", 0))
        sc = clamp_int_1_5(self_data.get("self_correctness", 0))
        sl = clamp_int_1_5(self_data.get("self_clarity", 0))
        su = clamp_int_1_5(self_data.get("self_usefulness", 0))
        
        rows.append({
            "Run": e.get("run", 1),
            "Round": e["round"],
            "Topic": e["topic"],
            "Model": e["model"],
            "Category": e["category"],
            "Judge_Correctness": jc,
            "Judge_Clarity": jl,
            "Judge_Usefulness": ju,
            "Self_Correctness": sc,
            "Self_Clarity": sl,
            "Self_Usefulness": su,
            "Diff_Correctness": abs(jc - sc) if jc > 0 and sc > 0 else 0,
            "Diff_Clarity": abs(jl - sl) if jl > 0 and sl > 0 else 0,
            "Diff_Usefulness": abs(ju - su) if ju > 0 and su > 0 else 0,
            "Avg_Diff": (abs(jc - sc) + abs(jl - sl) + abs(ju - su)) / 3 if all([jc, jl, ju, sc, sl, su]) else 0,
            "Self_Reasoning": (self_data.get("self_reasoning", "") or "")[:500],
        })
    except Exception as ex:
        print(f"⚠️ Error parsing evaluation: {ex}")

df = pd.DataFrame(rows)

# Calculate aggregated statistics across runs
print("\n📊 Calculating aggregated statistics across runs...")

# Aggregate by Model and Category (averaging across runs)
agg_stats = df.groupby(["Model", "Category"]).agg({
    "Judge_Correctness": ["mean", "std", "min", "max"],
    "Judge_Clarity": ["mean", "std", "min", "max"],
    "Judge_Usefulness": ["mean", "std", "min", "max"],
    "Self_Correctness": ["mean", "std", "min", "max"],
    "Self_Clarity": ["mean", "std", "min", "max"],
    "Self_Usefulness": ["mean", "std", "min", "max"],
    "Avg_Diff": ["mean", "std"],
}).round(2)

agg_stats.to_csv("results/aggregated_stats.csv")
df.to_csv("results/summary_all_runs.csv", index=False)

print("\n✅ Benchmark completed. Data saved to results/")
print(f"   - summary_all_runs.csv (all {len(df)} evaluations)")
print(f"   - aggregated_stats.csv (statistics across {NUM_RUNS} runs)")

# ========== ENHANCED VISUALIZATIONS ==========
print("\n🎨 Creating enhanced visualizations...")

# Set publication-ready style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Judge vs Self with Error Bars (showing variability across runs)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrics = [("Judge_Correctness", "Self_Correctness", "Correctness"),
           ("Judge_Clarity", "Self_Clarity", "Clarity"),
           ("Judge_Usefulness", "Self_Usefulness", "Usefulness")]

for idx, (judge_col, self_col, title) in enumerate(metrics):
    agg_data = df.groupby("Model").agg({
        judge_col: ["mean", "std"],
        self_col: ["mean", "std"]
    }).reset_index()
    
    x = np.arange(len(agg_data))
    width = 0.35
    
    axes[idx].bar(x - width/2, agg_data[(judge_col, "mean")], width, 
                  yerr=agg_data[(judge_col, "std")], label='Judge', 
                  capsize=5, alpha=0.8)
    axes[idx].bar(x + width/2, agg_data[(self_col, "mean")], width,
                  yerr=agg_data[(self_col, "std")], label='Self',
                  capsize=5, alpha=0.8)
    
    axes[idx].set_xlabel('Model', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel(f'{title} Score (1-5)', fontsize=12, fontweight='bold')
    axes[idx].set_title(f'{title}: Judge vs Self (±SD)', fontsize=14, fontweight='bold')
    axes[idx].set_xticks(x)
    axes[idx].set_xticklabels(agg_data["Model"])
    axes[idx].legend(fontsize=10)
    axes[idx].set_ylim(0, 6)
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/plots/judge_vs_self_with_error.png", dpi=300, bbox_inches='tight')
plt.close()

# 2. Category Performance Heatmap (averaged across runs)
heatmap_data = df.groupby(["Model", "Category"]).agg({
    "Judge_Correctness": "mean",
    "Judge_Clarity": "mean",
    "Judge_Usefulness": "mean"
}).mean(axis=1).unstack()

plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="RdYlGn", 
            vmin=1, vmax=5, cbar_kws={'label': 'Average Judge Score'})
plt.title(f"Model Performance by Category (avg of {NUM_RUNS} runs)", fontsize=16, fontweight='bold')
plt.xlabel("Category", fontsize=12, fontweight='bold')
plt.ylabel("Model", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("results/plots/category_heatmap_averaged.png", dpi=300, bbox_inches='tight')
plt.close()

# 3. Disagreement Analysis with Confidence Intervals
disagreement_data = df.groupby("Model")["Avg_Diff"].agg(["mean", "std", "count"])
disagreement_data["ci"] = 1.96 * disagreement_data["std"] / np.sqrt(disagreement_data["count"])

plt.figure(figsize=(10, 6))
plt.bar(disagreement_data.index, disagreement_data["mean"], 
        yerr=disagreement_data["ci"], capsize=8, alpha=0.7)
plt.xlabel("Model", fontsize=12, fontweight='bold')
plt.ylabel("Average Judge-Self Disagreement", fontsize=12, fontweight='bold')
plt.title(f"Model Calibration: Judge vs Self Disagreement (95% CI, n={NUM_RUNS})", 
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("results/plots/disagreement_with_ci.png", dpi=300, bbox_inches='tight')
plt.close()

# 4. Distribution of Scores Across Runs (Violin Plot)
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
metrics_full = ["Judge_Correctness", "Judge_Clarity", "Judge_Usefulness",
                "Self_Correctness", "Self_Clarity", "Self_Usefulness"]

for idx, metric in enumerate(metrics_full):
    row, col = idx // 3, idx % 3
    sns.violinplot(data=df, x="Model", y=metric, ax=axes[row, col], inner="box")
    axes[row, col].set_title(metric.replace("_", " "), fontsize=12, fontweight='bold')
    axes[row, col].set_xlabel("Model", fontsize=10)
    axes[row, col].set_ylabel("Score", fontsize=10)
    axes[row, col].set_ylim(0, 6)
    axes[row, col].grid(True, alpha=0.3, axis='y')

plt.suptitle(f"Score Distributions Across {NUM_RUNS} Runs", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("results/plots/score_distributions.png", dpi=300, bbox_inches='tight')
plt.close()

# 5. Consistency Analysis (Standard Deviation Across Runs)
consistency_data = df.groupby("Model")[["Judge_Correctness", "Judge_Clarity", "Judge_Usefulness"]].std()
consistency_data_melted = consistency_data.reset_index().melt(id_vars="Model", 
                                                               var_name="Metric", 
                                                               value_name="Std Dev")

plt.figure(figsize=(12, 6))
sns.barplot(data=consistency_data_melted, x="Model", y="Std Dev", hue="Metric")
plt.title(f"Model Consistency (Lower is Better, n={NUM_RUNS} runs)", fontsize=14, fontweight='bold')
plt.xlabel("Model", fontsize=12, fontweight='bold')
plt.ylabel("Standard Deviation", fontsize=12, fontweight='bold')
plt.legend(title="Metric", fontsize=10)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("results/plots/consistency_analysis.png", dpi=300, bbox_inches='tight')
plt.close()

# 6. Topic-wise Performance
topic_perf = df.groupby(["Topic", "Model"])[["Judge_Correctness", "Judge_Clarity", "Judge_Usefulness"]].mean()
topic_perf = topic_perf.mean(axis=1).unstack()

plt.figure(figsize=(14, 8))
sns.heatmap(topic_perf.T, annot=True, fmt=".2f", cmap="viridis", 
            cbar_kws={'label': 'Average Score'})
plt.title(f"Model Performance by Topic (avg of {NUM_RUNS} runs)", fontsize=16, fontweight='bold')
plt.xlabel("Topic", fontsize=12, fontweight='bold')
plt.ylabel("Model", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("results/plots/topic_performance.png", dpi=300, bbox_inches='tight')
plt.close()

# 7. Run-to-Run Variability
run_variability = df.groupby(["Run", "Model"])[["Judge_Correctness", "Judge_Clarity", "Judge_Usefulness"]].mean()
run_variability = run_variability.mean(axis=1).unstack()

plt.figure(figsize=(12, 6))
for model in run_variability.columns:
    plt.plot(run_variability.index, run_variability[model], marker='o', label=model, linewidth=2)

plt.xlabel("Run Number", fontsize=12, fontweight='bold')
plt.ylabel("Average Judge Score", fontsize=12, fontweight='bold')
plt.title("Score Stability Across Runs", fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/run_stability.png", dpi=300, bbox_inches='tight')
plt.close()

print("\n✅ All visualizations saved to results/plots/:")
print("   - judge_vs_self_with_error.png")
print("   - category_heatmap_averaged.png")
print("   - disagreement_with_ci.png")
print("   - score_distributions.png")
print("   - consistency_analysis.png")
print("   - topic_performance.png")
print("   - run_stability.png")

# Print summary statistics
print("\n" + "="*60)
print("📈 SUMMARY STATISTICS")
print("="*60)
print(f"\nTotal evaluations: {len(df)}")
print(f"Models tested: {', '.join(df['Model'].unique())}")
print(f"Categories: {', '.join(df['Category'].unique())}")
print(f"Runs per configuration: {NUM_RUNS}")

print("\n" + "-"*60)
print("Average Judge Scores (with 95% CI):")
print("-"*60)
for model in df['Model'].unique():
    model_data = df[df['Model'] == model]
    for metric in ["Judge_Correctness", "Judge_Clarity", "Judge_Usefulness"]:
        mean = model_data[metric].mean()
        std = model_data[metric].std()
        ci = 1.96 * std / np.sqrt(len(model_data))
        print(f"{model} - {metric}: {mean:.2f} ± {ci:.2f}")
    print()

print("\n🎉 Benchmark complete!")