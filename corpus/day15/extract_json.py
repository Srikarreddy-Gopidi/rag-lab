import json
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"

# ---- test set: (posting text, expected values for the fields we check) ----
POSTINGS = [
    ("Northwind Labs is hiring a Machine Learning Engineer in Austin, TX (hybrid, 3 days in office). "
     "3+ years with Python and PyTorch required; experience with RAG pipelines is a plus. "
     "Salary: $140,000-$170,000.",
     {"work_mode": "hybrid", "salary_min": 140000, "salary_max": 170000, "years_experience": 3}),

    ("Fully remote! Junior Data Scientist at Brightpath. Skills: SQL, pandas, scikit-learn. "
     "No prior experience required. Pay: 85k/year.",
     {"work_mode": "remote", "salary_min": 85000, "salary_max": 85000, "years_experience": 0}),

    ("Senior AI Engineer at Quantis. On-site in New York. 5-7 years building ML systems; "
     "Kubernetes, AWS, LLM fine-tuning (LoRA). Compensation: competitive.",
     {"work_mode": "onsite", "salary_min": None, "salary_max": None, "years_experience": 5}),

    ("Small startup looking for someone to own our recommendation system. Python, Spark. "
     "Remote-friendly (US time zones). $60/hour contract.",
     {"work_mode": "remote", "salary_min": 124800, "salary_max": 124800, "years_experience": None}),

    ("MLOps Engineer, Helix Health, Boston (hybrid). Requirements: {Docker, MLflow, Airflow}; 4+ yrs. "
     "Salary range: USD 130K - 150K.",
     {"work_mode": "hybrid", "salary_min": 130000, "salary_max": 150000, "years_experience": 4}),
]

# ---- the schema our code expects ----
NoneType = type(None)
SCHEMA = {
    "title": str, "company": (str, NoneType), "location": (str, NoneType), "work_mode": str,
    "salary_min": (int, NoneType), "salary_max": (int, NoneType),
    "skills": list, "years_experience": (int, NoneType),
}
WORK_MODES = {"remote", "hybrid", "onsite", "unknown"}

# ---- two prompts ----
def prompt_casual(posting):
    return None, f"Extract the job details from this posting as JSON.\n\n{posting}"

def prompt_strict(posting):
    system = "You extract structured data from job postings. You reply with JSON only."
    user = f"""Extract the job details from the posting below.

Return one JSON object with exactly these keys:
- "title": string
- "company": string, or null if not stated
- "location": string, or null if not stated
- "work_mode": one of "remote", "hybrid", "onsite", "unknown"
- "salary_min": integer, USD per year, or null if not stated
- "salary_max": integer, USD per year, or null if not stated
- "skills": list of strings (tools and technologies only)
- "years_experience": integer, the minimum years required; 0 if no experience is required; null if not stated

Rules:
- Write numbers in full: 85k is 85000.
- If only one pay figure is given, use it for both salary_min and salary_max.
- If pay is hourly, multiply by 2080 to get a yearly figure.
- Output only the JSON object. No code fences, no explanation.

<posting>
{posting}
</posting>"""
    return system, user

PROMPTS = {"casual": prompt_casual, "strict": prompt_strict}

def call(system, user):
    kwargs = dict(model=MODEL, max_tokens=600, messages=[{"role": "user", "content": user}])
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if b.type == "text").strip()

# ---- validation: parse → schema → field values ----
def check(output, expected):
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return None, ["not valid JSON"], 0
    problems = []
    if not isinstance(data, dict):
        return data, ["not a JSON object"], 0
    extra, missing = set(data) - set(SCHEMA), set(SCHEMA) - set(data)
    if extra or missing:
        problems.append(f"keys: extra={sorted(extra)} missing={sorted(missing)}")
    for key, types in SCHEMA.items():
        if key in data and not isinstance(data[key], types):
            problems.append(f"{key} has type {type(data[key]).__name__}")
    if data.get("work_mode") not in WORK_MODES:
        problems.append(f"work_mode={data.get('work_mode')!r} not allowed")
    correct = sum(data.get(k) == v for k, v in expected.items())
    return data, problems, correct

# ---- run ----
for name, build in PROMPTS.items():
    parsed = valid = correct_total = 0
    print(f"\n=== {name} ===")
    for i, (posting, expected) in enumerate(POSTINGS, 1):
        out = call(*build(posting))
        data, problems, correct = check(out, expected)
        parsed += data is not None
        valid += data is not None and not problems
        correct_total += correct
        if problems or correct < len(expected):
            print(f"  posting {i}: {problems or 'schema OK'}")
            if data is None:
                print(f"    raw output starts: {out[:80]!r}")
            else:
                for k, v in expected.items():
                    if data.get(k) != v:
                        print(f"    {k}: expected {v!r}, got {data.get(k)!r}")
    print(f"  parsed: {parsed}/5   schema valid: {valid}/5   fields correct: {correct_total}/20")