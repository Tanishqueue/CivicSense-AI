"""
STAGE 3 : LLM AS JUDGE (OLLAMA)

Gold Answer Based Evaluation
(No corpus needed)

Input:
evaluation_results_full.json

Output:
evaluation_results_judged.json
evaluation_summary_final.txt
"""

import json
import time
import numpy as np
from tqdm import tqdm
import ollama


INPUT_FILE = "evaluation_results_full.json"

OUTPUT_FILE = "evaluation_results_judged.json"

SUMMARY_FILE = "evaluation_summary_final.txt"

MODEL_NAME = "phi3:latest"

SLEEP_TIME = 0.15


def build_prompt(question, gold, model_answer):

    return f"""
You are a STRICT LEGAL evaluator.

Evaluate correctness of MODEL ANSWER.

QUESTION:
{question}

EXPECTED ANSWER:
{gold}

MODEL ANSWER:
{model_answer}

Scoring:

1.0 = Correct and consistent with expected answer.

0.5 = Partially correct.

0.0 = Incorrect or hallucinated.

Return JSON ONLY:

{{
"faithfulness_score": number,
"reason": "short explanation"
}}

Do not add extra text.
"""


def judge(prompt):

    try:

        response = ollama.chat(

            model = MODEL_NAME,

            messages=[
                {
                    "role":"user",
                    "content":prompt
                }
            ],

            options={
                "temperature":0
            }
        )

        output = response["message"]["content"]

    except Exception as e:

        return 0.0, f"ollama_error:{str(e)}"


    try:

        start = output.find("{")

        end = output.rfind("}") + 1

        js = json.loads(output[start:end])

        score = float(js.get("faithfulness_score",0.0))

        reason = js.get("reason","")

        return score,reason

    except Exception:

        return 0.0,"parse_failure"



print("\n--- STAGE 3 : LLM AS JUDGE ---")

with open(INPUT_FILE,"r",encoding="utf-8") as f:

    results = json.load(f)


scores = []

hallucinations = 0


for r in tqdm(results,desc="Judging"):

    prompt = build_prompt(

        r.get("question",""),

        r.get("gold_answer",""),

        r.get("model_answer","")

    )

    score,reason = judge(prompt)

    r["faithfulness_score"] = score

    r["hallucination_flag"] = 1 if score == 0 else 0

    r["judge_reason"] = reason

    scores.append(score)

    if score == 0:

        hallucinations += 1

    time.sleep(SLEEP_TIME)


avg = float(np.mean(scores))

halluc_rate = hallucinations / len(scores)


summary = f"""
--- LLM AS JUDGE SUMMARY ---

Average Faithfulness Score:
{avg:.4f}

Hallucination Rate:
{halluc_rate * 100:.2f} %

Total Questions:
{len(scores)}
"""


with open(OUTPUT_FILE,"w",encoding="utf-8") as f:

    json.dump(results,f,indent=2,ensure_ascii=False)


with open(SUMMARY_FILE,"w") as f:

    f.write(summary)


print(summary)

print("\nStage 3 Complete.")