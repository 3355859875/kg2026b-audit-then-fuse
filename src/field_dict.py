"""S2b：映射字段的说明（给 LLM 的输入）。

只写量表 / 问卷本身的公开定义和本数据集里的取值编码（编码按 soft_prior.py 统计的实际取值核对过），
不写诊断阈值——阈值和方向要由 LLM 给出，再和种子表的手写规则对比。
"""

NPI = "NPI-Q (Neuropsychiatric Inventory Questionnaire, informant-rated) item: {what} in the past month. Coding: 0 = absent, 1 = mild, 2 = moderate, 3 = severe."
FAQ_NACC = "FAQ (Functional Activities Questionnaire, informant-rated) item: {what}. Coding: 0 = normal, 1 = has difficulty but does by self, 2 = requires assistance, 3 = dependent."
FAQ_ADNI = "FAQ (Functional Activities Questionnaire, informant-rated) item: {what}. Coding: 0 = normal, 1 = never did but could do now, 2 = never did and would have difficulty now, 3 = has difficulty but does by self, 4 = requires assistance, 5 = dependent."
HIS_NACC = "Medical history (UDS health history form): {what}. Coding: 0 = absent, 1 = recent / active, 2 = remote / inactive."
HIS_ADNI = "Medical history: {what}. Coding: 0 = no, 1 = yes (stroke coded 0 = no, 2 = yes)."
HIS_BIN = "Medical history: {what}. Coding: 0 = no, 1 = yes."

_npi = {"npiq_DEL": "delusions", "npiq_HALL": "hallucinations", "npiq_AGIT": "agitation / aggression",
        "npiq_DEPD": "depression / dysphoria", "npiq_ANX": "anxiety", "npiq_ELAT": "elation / euphoria",
        "npiq_APA": "apathy / indifference", "npiq_DISN": "disinhibition", "npiq_IRR": "irritability / lability",
        "npiq_MOT": "aberrant motor behavior", "npiq_NITE": "nighttime behaviors / sleep disturbance",
        "npiq_APP": "appetite / eating changes"}
_faq = {"faq_BILLS": "writing checks, paying bills, balancing a checkbook",
        "faq_TAXES": "assembling tax records, business affairs or papers",
        "faq_SHOPPING": "shopping alone for clothes, household necessities or groceries",
        "faq_GAMES": "playing a game of skill such as bridge or chess, working on a hobby",
        "faq_STOVE": "heating water, making a cup of coffee, turning off the stove",
        "faq_MEALPREP": "preparing a balanced meal",
        "faq_EVENTS": "keeping track of current events",
        "faq_PAYATTN": "paying attention to and understanding a TV program, book or magazine",
        "faq_REMDATES": "remembering appointments, family occasions, holidays, medications",
        "faq_TRAVEL": "traveling out of the neighborhood, driving, or arranging public transportation"}
_his = {"his_CVHATT": "heart attack / cardiac arrest", "his_CVAFIB": "atrial fibrillation",
        "his_CVCHF": "congestive heart failure", "his_CBSTROKE": "stroke", "his_CBTIA": "transient ischemic attack",
        "his_SEIZURES": "seizures", "his_HYPERTEN": "hypertension", "his_HYPERCHO": "hypercholesterolemia",
        "his_DIABETES": "diabetes", "his_THYROID": "thyroid disease", "his_B12DEF": "vitamin B12 deficiency",
        "his_PSYCDIS": "other psychiatric disorder", "his_OCD": "obsessive-compulsive disorder",
        "his_ANXIETY": "anxiety disorder", "his_SCHIZ": "schizophrenia", "his_BIPOLAR": "bipolar disorder",
        "his_PTSD": "post-traumatic stress disorder", "his_ALCOHOL": "alcohol abuse",
        "his_Alcohol": "alcohol abuse"}

TESTS = {
    "lm_imm": "Logical Memory IA immediate recall (Wechsler Memory Scale-Revised, story units recalled), raw score 0-25.",
    "lm_del": "Logical Memory IIA delayed recall (Wechsler Memory Scale-Revised, story units recalled after ~20-30 min), raw score 0-25.",
    "craft_imm": "Craft Story 21 immediate recall (verbatim units), raw score 0-44 (observed 0-25 here).",
    "craft_del": "Craft Story 21 delayed recall (verbatim units), raw score 0-44 (observed 0-25 here).",
    "boston": "Boston Naming Test, 30 odd-numbered items, total correct (0-30).",
    "mint": "Multilingual Naming Test (MINT), total correct (0-32).",
    "animal": "Category fluency: number of animals named in 60 seconds.",
    "vege": "Category fluency: number of vegetables named in 60 seconds.",
    "Fwords": "Phonemic (letter) fluency: number of words beginning with F in 60 seconds.",
    "trailA": "Trail Making Test Part A, completion time in seconds (max 150).",
    "trailB": "Trail Making Test Part B, completion time in seconds (max 300).",
    "digitF": "WMS-R Digit Span Forward, number of trials correct (0-12).",
    "digitFL": "WMS-R Digit Span Forward, longest span length (0-8).",
    "digitB": "WMS-R Digit Span Backward, number of trials correct (0-12).",
    "digitBL": "WMS-R Digit Span Backward, longest span length (0-7).",
    "numberF": "Number Span Forward (UDS v3), number of trials correct (0-14).",
    "numberFL": "Number Span Forward (UDS v3), longest span length (0-9).",
    "numberB": "Number Span Backward (UDS v3), number of trials correct (0-14).",
    "numberBL": "Number Span Backward (UDS v3), longest span length (0-8).",
    "gds": "Geriatric Depression Scale, 15-item short form, total score (0-15).",
    "mmse": "Mini-Mental State Examination total score (0-30).",
    "moca": "Montreal Cognitive Assessment total score (0-30).",
    "cdr": "Clinical Dementia Rating global score (0, 0.5, 1, 2, 3).",
    "cdrSum": "Clinical Dementia Rating sum of boxes (0-18).",
}


def describe(dataset, field):
    if field in TESTS:
        return TESTS[field]
    if field in _npi:
        return NPI.format(what=_npi[field])
    if field in _faq:
        return (FAQ_NACC if dataset == "NACC" else FAQ_ADNI).format(what=_faq[field])
    if field in ("his_DEP2YRS", "his_DEPOTHR"):
        what = "active depression in the last 2 years" if field == "his_DEP2YRS" else "depression episodes more than 2 years ago"
        return HIS_BIN.format(what=what)
    if field in _his:
        return (HIS_NACC if dataset == "NACC" else HIS_ADNI).format(what=_his[field])
    raise KeyError(field)
