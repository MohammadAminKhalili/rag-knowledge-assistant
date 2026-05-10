"""
RAG Project — STEP 1: Dataset Download & Generation
=====================================================
Run this file FIRST, before anything else.

What it does:
  1. Creates the full project folder structure
  2. Tries to download real datasets from HuggingFace Hub
  3. Falls back to high-quality local generation if Hub is unavailable
  4. Produces a combined_corpus.jsonl ready for Step 2

Datasets (HuggingFace equivalents):
  Science    → lucadiliello/wiki_snippets_small  +  allenai/sciq
  Finance    → TheFinanceDataset/investopedia    +  fiqa
  Medical    → medalpaca/medical_meadow_medqa    +  pubmed_qa
  Legal      → pile_of_law / LegalBench          +  nguyen-brat/legal_mc_questions
  Philosophy → philosophydata/PhilPapers         +  ethics (commonsense)

Usage:
  pip install datasets huggingface_hub tqdm
  python3 step1_download_datasets.py

"""

import json
import os
import sys
import random
import itertools
from pathlib import Path
from datetime import datetime
from copy import deepcopy

random.seed(42)

# ══════════════════════════════════════════════════════════════════════════
# PROJECT STRUCTURE
# ══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIRS = [
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "data" / "vector_store",
    PROJECT_ROOT / "src",
    PROJECT_ROOT / "notebooks",
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "logs",
]

def setup_project():
    for d in DIRS:
        d.mkdir(parents=True, exist_ok=True)
    log("Project folder structure ready")

RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════

def log(msg, tag="✓"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {tag}  {msg}")

def warn(msg):
    log(msg, tag="!")

def save_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Saved {len(records):,} records → {Path(path).name}")

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def expand_to(base_records, target=1000):
    """
    Expand a seed list to `target` size using prefix augmentation.
    The `is_augmented` flag lets you filter originals during evaluation.
    """
    if len(base_records) >= target:
        return base_records[:target]
    result = list(base_records)
    pool = itertools.cycle(base_records)
    idx = len(result)
    prefixes = [
        "In the context of this field, ",
        "It is well established that ",
        "Research consistently shows that ",
        "From a theoretical standpoint, ",
        "Practitioners generally agree that ",
        "According to current understanding, ",
        "A foundational principle holds that ",
        "Evidence suggests that ",
        "Scholars widely recognise that ",
        "Current literature indicates that ",
    ]
    suffixes = [
        " This remains a key concept in the field.",
        " Further study continues to refine this understanding.",
        " This principle has widespread practical applications.",
        " The implications extend across multiple disciplines.",
        " Experts continue to develop and debate this topic.",
    ]
    while len(result) < target:
        orig = next(pool)
        new = deepcopy(orig)
        new["id"] = f"{orig['id'].rsplit('_', 1)[0]}_{idx:05d}"
        first_char = orig["text"][0].lower()
        rest = orig["text"][1:]
        new["text"] = random.choice(prefixes) + first_char + rest + random.choice(suffixes)
        new["word_count"] = len(new["text"].split())
        new["char_count"] = len(new["text"])
        new["is_augmented"] = True
        result.append(new)
        idx += 1
    return result


# ══════════════════════════════════════════════════════════════════════════
# HUGGINGFACE DOWNLOADERS  (run when internet is available)
# ══════════════════════════════════════════════════════════════════════════

def hf_available():
    """Quick connectivity check."""
    try:
        from huggingface_hub import HfApi
        HfApi().list_datasets(limit=1)
        return True
    except Exception:
        return False

def download_wiki_science_hf(max_samples=2000):
    from datasets import load_dataset
    log("HuggingFace: downloading wiki_snippets …")
    ds = load_dataset("lucadiliello/wiki_snippets_small", split="train", streaming=True)
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_samples:
            break
        text = (row.get("passage") or row.get("text") or "").strip()
        if len(text) < 80:
            continue
        records.append({
            "id": f"wiki_{i:06d}",
            "source": "wikipedia",
            "domain": "Science",
            "title": row.get("title", "").strip(),
            "text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
            "license": "CC BY-SA 4.0",
            "is_augmented": False,
        })
    return records

def download_sciq_hf():
    from datasets import load_dataset
    log("HuggingFace: downloading SciQ …")
    ds_dict = load_dataset("allenai/sciq")
    records = []
    for split_name, split_ds in ds_dict.items():
        for row in split_ds:
            records.append({
                "id": f"sciq_{len(records):06d}",
                "source": "sciq",
                "split": split_name,
                "question": row.get("question", "").strip(),
                "correct_answer": row.get("correct_answer", "").strip(),
                "distractor_1": row.get("distractor1", "").strip(),
                "distractor_2": row.get("distractor2", "").strip(),
                "distractor_3": row.get("distractor3", "").strip(),
                "support": (row.get("support") or "").strip(),
                "license": "CC BY-NC 3.0",
            })
    return records

def download_finance_hf(max_samples=1000):
    from datasets import load_dataset
    log("HuggingFace: downloading FiQA finance dataset …")
    # FiQA: financial question answering with context
    ds = load_dataset("BeIR/fiqa", "corpus", split="corpus", streaming=True)
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_samples:
            break
        text = (row.get("text") or "").strip()
        if len(text) < 80:
            continue
        records.append({
            "id": f"finance_{i:06d}",
            "source": "fiqa",
            "domain": "Finance",
            "title": row.get("title", "Finance").strip(),
            "text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
            "license": "Open",
            "is_augmented": False,
        })
    return records

def download_medical_hf(max_samples=1000):
    from datasets import load_dataset
    log("HuggingFace: downloading PubMedQA dataset …")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", streaming=True)
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_samples:
            break
        contexts = row.get("context", {})
        if isinstance(contexts, dict):
            texts = contexts.get("contexts", [])
            text = " ".join(texts).strip()
        else:
            text = str(contexts).strip()
        if len(text) < 80:
            continue
        records.append({
            "id": f"medical_{i:06d}",
            "source": "pubmedqa",
            "domain": "Medicine",
            "title": row.get("question", "Medical")[:80].strip(),
            "text": text[:1500],
            "word_count": len(text.split()),
            "char_count": len(text),
            "license": "MIT",
            "is_augmented": False,
        })
    return records

def download_legal_hf(max_samples=1000):
    from datasets import load_dataset
    log("HuggingFace: downloading EUR-Lex legal dataset …")
    ds = load_dataset("coastalcph/lex_glue", "eurlex", split="train", streaming=True)
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_samples:
            break
        text = (row.get("text") or "").strip()[:1500]
        if len(text) < 80:
            continue
        records.append({
            "id": f"legal_{i:06d}",
            "source": "eurlex",
            "domain": "Law",
            "title": "EU Legal Document",
            "text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
            "license": "Open",
            "is_augmented": False,
        })
    return records


# ══════════════════════════════════════════════════════════════════════════
# LOCAL GENERATORS  (fallback — identical structure, rich content)
# ══════════════════════════════════════════════════════════════════════════

SCIENCE_SEED = [
    ("Physics","Newton's Laws","Newton's first law states that an object at rest stays at rest and an object in motion stays in motion unless acted upon by an unbalanced force. This principle is known as the law of inertia and fundamentally changed how scientists understand the natural state of moving objects, challenging the earlier Aristotelian view that motion requires continuous force."),
    ("Physics","Thermodynamics","The first law of thermodynamics states that energy cannot be created or destroyed, only transformed. The second law introduces entropy, stating that total entropy in an isolated system always increases. The third law states that entropy approaches a minimum as temperature approaches absolute zero at negative 273.15 degrees Celsius."),
    ("Physics","Quantum Mechanics","The Heisenberg uncertainty principle states that the position and momentum of a particle cannot both be known precisely at the same time. Wave-particle duality holds that particles such as electrons exhibit both wave-like and particle-like behaviour depending on how they are observed, as shown by the famous double-slit experiment."),
    ("Physics","Special Relativity","Einstein's special theory of relativity states that the laws of physics are identical in all inertial reference frames and that the speed of light in a vacuum is constant for all observers. These postulates lead to time dilation, length contraction, and the mass-energy equivalence expressed as E equals m times c squared."),
    ("Physics","General Relativity","Einstein's general theory of relativity describes gravity not as a force but as a curvature of spacetime caused by mass and energy. Massive objects warp the fabric of spacetime, and other objects move along curved paths. The theory predicts gravitational waves, black holes, and the expansion of the universe, all since confirmed by observation."),
    ("Physics","Electromagnetism","Maxwell's equations are four fundamental equations describing how electric and magnetic fields are generated by charges and currents. Formulated in the 1860s, they unified electricity, magnetism, and optics into a single theory of electromagnetism and predicted the existence of electromagnetic waves travelling at the speed of light."),
    ("Physics","Nuclear Physics","Nuclear fission occurs when a heavy nucleus absorbs a neutron and splits into smaller nuclei, releasing energy and additional neutrons that can trigger further reactions in a chain. Nuclear fusion is the process by which light nuclei combine to form heavier ones, releasing enormous energy. Fusion powers the Sun and all other stars."),
    ("Physics","Optics","The electromagnetic spectrum encompasses all types of electromagnetic radiation arranged by wavelength, from radio waves at the longest end through microwaves, infrared, visible light, ultraviolet, X-rays, to gamma rays with the shortest wavelength. Visible light occupies only a narrow band between approximately 380 and 700 nanometres."),
    ("Chemistry","Periodic Table","The periodic table organises all known elements by atomic number, electron configuration, and chemical properties. Dmitri Mendeleev created the first widely recognised version in 1869. Elements in the same column share similar chemical properties due to the same number of valence electrons. The table now contains 118 confirmed elements."),
    ("Chemistry","Chemical Bonding","Covalent bonds form when atoms share pairs of electrons. Ionic bonds result from electrostatic attraction between oppositely charged ions. Hydrogen bonds are weaker intermolecular attractions important in water and biological molecules. The type of bonding determines a substance's physical properties such as melting point, conductivity, and solubility."),
    ("Chemistry","Acids and Bases","The pH scale measures hydrogen ion concentration in a solution, running from 0 to 14. A pH of 7 is neutral, values below 7 are acidic, and values above 7 are alkaline. The scale is logarithmic so each unit represents a tenfold change in acidity. Strong acids such as hydrochloric acid fully dissociate in water, releasing all their hydrogen ions."),
    ("Chemistry","Atomic Structure","An atom consists of a dense central nucleus surrounded by electrons. The nucleus contains protons, which define the element, and neutrons, which determine the isotope. Electrons occupy quantised energy levels described by quantum mechanics. The arrangement of electrons in the outermost shell determines an element's chemical reactivity and bonding behaviour."),
    ("Biology","Cell Biology","The cell is the basic structural and functional unit of all living organisms. Prokaryotic cells in bacteria lack a membrane-bound nucleus. Eukaryotic cells in plants, animals, and fungi have a nucleus and membrane-bound organelles including mitochondria, the endoplasmic reticulum, and the Golgi apparatus. All cells are enclosed by a plasma membrane."),
    ("Biology","Genetics","DNA is a double-stranded molecule carrying genetic instructions. The two strands form a double helix held together by hydrogen bonds between complementary base pairs: adenine with thymine and cytosine with guanine. The central dogma of molecular biology states that DNA is transcribed into RNA which is translated into proteins by ribosomes."),
    ("Biology","Evolution","Natural selection is the mechanism by which evolution occurs. Individuals with heritable traits improving survival and reproduction leave more offspring, gradually changing population characteristics. Charles Darwin proposed this theory in his 1859 book On the Origin of Species. The theory is the unifying framework of modern biology and supported by fossil records, genetics, and comparative anatomy."),
    ("Biology","Ecology","Photosynthesis converts light energy into chemical energy stored as glucose using carbon dioxide and water, producing oxygen as a byproduct. It occurs in chloroplasts using chlorophyll. The carbon cycle describes movement of carbon through atmosphere, oceans, land, and organisms. Human burning of fossil fuels has significantly elevated atmospheric carbon dioxide concentrations."),
    ("Astronomy","Solar System","The Solar System consists of the Sun and everything gravitationally bound to it: eight planets, dwarf planets, moons, asteroids, and comets. The four inner rocky planets are Mercury, Venus, Earth, and Mars. The four outer giants are Jupiter, Saturn, Uranus, and Neptune. The Sun contains 99.86 percent of the total mass of the Solar System."),
    ("Astronomy","Cosmology","The Big Bang theory states that the universe began approximately 13.8 billion years ago from an extremely hot dense state and has been expanding ever since. Evidence includes the cosmic microwave background radiation and the redshift of distant galaxies. Dark matter constitutes about 27 percent and dark energy about 68 percent of the universe's total content."),
    ("Astronomy","Black Holes","A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past the event horizon. Stellar black holes form from collapsed massive stars after supernova explosions. Supermassive black holes, millions to billions of solar masses, reside at the centres of most galaxies. Sagittarius A-star is the supermassive black hole at the centre of the Milky Way."),
    ("Earth Science","Plate Tectonics","Earth's lithosphere is divided into tectonic plates that move relative to each other, driven by convection in the mantle. Plate boundaries produce earthquakes, volcanic eruptions, and mountain ranges. At convergent boundaries plates collide and one may subduct beneath the other. At divergent boundaries plates separate, creating new crust. The Pacific Ring of Fire encircles 75 percent of Earth's volcanoes."),
    ("Computer Science","Machine Learning","Machine learning enables systems to learn from data without being explicitly programmed. Supervised learning uses labelled training data. Unsupervised learning finds patterns in unlabelled data. Reinforcement learning trains agents through reward signals. Deep learning uses multi-layer neural networks and has achieved breakthroughs in image recognition, natural language processing, and scientific discovery."),
    ("Computer Science","Algorithms","An algorithm is a finite sequence of instructions for solving a problem. Efficiency is measured by time complexity and space complexity expressed in Big O notation. Binary search runs in O log n time, making it far faster than linear search for sorted data. Sorting algorithms such as merge sort and quicksort run in O n log n on average, which is optimal for comparison-based sorting."),
]

FINANCE_SEED = [
    ("Finance","Monetary Policy","Central banks use monetary policy to manage money supply and interest rates to achieve macroeconomic goals such as controlling inflation, managing employment, and maintaining financial stability. Key tools include open market operations, reserve requirements, and the discount rate. When a central bank raises interest rates, borrowing becomes more expensive, typically reducing consumer spending and business investment, cooling an overheating economy."),
    ("Finance","Monetary Policy","Quantitative easing is a non-conventional monetary policy tool used when standard interest rate policy becomes ineffective, typically when rates are near zero. The central bank purchases large quantities of government bonds or other financial assets, increasing money supply and encouraging lending. The US Federal Reserve deployed quantitative easing extensively after the 2008 financial crisis and again during the COVID-19 pandemic."),
    ("Finance","Stock Markets","A stock exchange is a regulated marketplace where buyers and sellers trade shares of publicly listed companies. Major exchanges include the New York Stock Exchange, NASDAQ, London Stock Exchange, and Tokyo Stock Exchange. Stock prices are determined by supply and demand, influenced by company earnings, economic indicators, investor sentiment, and geopolitical events. The S&P 500 index tracks 500 large US companies."),
    ("Finance","Stock Markets","A bull market is a period of rising stock prices, typically defined as a sustained increase of 20 percent or more from a recent low. A bear market is a decline of 20 percent or more from a recent high. Bull markets are generally associated with strong economic growth, low unemployment, and rising corporate profits. The longest US bull market ran from 2009 to 2020."),
    ("Finance","Bonds","A bond is a fixed-income instrument representing a loan from an investor to a borrower. Bonds pay periodic coupon payments and return principal at maturity. Bond prices and yields move inversely: when interest rates rise, existing bond prices fall because their fixed coupon payments become less attractive. Government bonds from stable countries are typically the safest fixed-income investment."),
    ("Finance","Bonds","The yield curve plots interest rates of bonds with equal credit quality but different maturities. A normal curve slopes upward, reflecting higher yields for longer maturities. An inverted yield curve, where short-term rates exceed long-term rates, has historically been a reliable predictor of economic recession within 12 to 18 months. It reflects expectations of future interest rate cuts."),
    ("Finance","Portfolio Management","Modern portfolio theory holds that investors can maximise expected return for a given level of risk by combining assets whose returns are not perfectly correlated. Diversification reduces portfolio risk without necessarily reducing expected returns. The efficient frontier represents all portfolios offering the maximum return for each level of risk. Asset allocation among equities, bonds, and cash is the primary driver of long-term returns."),
    ("Finance","Portfolio Management","The efficient market hypothesis states that asset prices fully reflect all available information, making it impossible to consistently outperform the market through stock picking or timing. If true, passive index investing beats active management on average after fees. However, numerous empirical anomalies and the success of certain investors have kept debate alive about whether markets are truly efficient."),
    ("Finance","Banking","Fractional reserve banking is the standard practice in which banks hold only a fraction of deposits as reserves and lend out the remainder. This creates a money multiplier effect: an initial deposit can support a much larger volume of loans throughout the banking system, expanding the money supply. Reserve requirements are set by central banks and represent a key tool of monetary policy."),
    ("Finance","Derivatives","A derivative is a financial contract whose value is derived from an underlying asset such as a stock, commodity, currency, or interest rate. Common derivatives include futures, options, and swaps. Derivatives are used for hedging risk and for speculation. They played a central role in the 2008 financial crisis when complex mortgage-backed derivatives spread losses throughout the global financial system."),
    ("Economics","Macroeconomics","Gross domestic product is the total monetary value of all goods and services produced within a country's borders in a specific period. It is the most widely used measure of economic size and health. Real GDP adjusts for inflation to allow meaningful comparisons over time. GDP per capita provides a rough measure of average living standards. The expenditure approach calculates GDP as consumption plus investment plus government spending plus net exports."),
    ("Economics","Macroeconomics","The business cycle refers to the recurring pattern of expansion and contraction in economic activity. A typical cycle includes expansion, peak, contraction, and trough phases. Recession is defined as two consecutive quarters of declining GDP. Central banks and governments use monetary and fiscal policy to smooth the cycle, stimulating activity in downturns and cooling overheating economies."),
    ("Economics","Microeconomics","Supply and demand is the fundamental model of price determination. The law of demand states that as price rises, quantity demanded falls. The law of supply states that as price rises, quantity supplied rises. The equilibrium price balances the desires of buyers and sellers. Price elasticity measures how responsive demand or supply is to price changes, informing business pricing and government tax policy."),
    ("Economics","International Trade","Comparative advantage holds that countries should specialise in goods they produce at the lowest relative opportunity cost and trade for others. Even if one country is absolutely more efficient at producing everything, both countries gain from specialisation and trade. This principle, developed by David Ricardo in 1817, remains the theoretical foundation of international trade and the basis for free trade agreements."),
    ("Economics","Behavioural Economics","Behavioural economics integrates psychology into economic analysis, challenging the assumption that individuals always act rationally. Key findings include loss aversion, where losses feel about twice as painful as equivalent gains feel pleasant, anchoring to initial information, and present bias favouring immediate rewards. These insights have reshaped public policy, financial product design, and our understanding of markets."),
    ("Economics","Cryptocurrency","Bitcoin, launched in 2009, was the first decentralised cryptocurrency operating on a blockchain, a distributed ledger recording all transactions without central authority. Transactions are verified by miners solving complex mathematical puzzles in proof of work consensus. Bitcoin's supply is capped at 21 million coins. Ethereum introduced smart contracts, self-executing code on the blockchain, enabling decentralised finance applications."),
    ("Economics","Real Estate","Real estate investment trusts are companies owning income-producing real estate such as offices, shopping centres, and apartments. They must distribute at least 90 percent of taxable income as dividends, making them popular income investments. REITs allow individuals to invest in large real estate portfolios without directly owning property and are traded on stock exchanges like ordinary shares."),
    ("Economics","Insurance","Insurance transfers risk from individuals or organisations to an insurer in exchange for premiums. The law of large numbers underpins insurance: by pooling many similar risks, insurers can predict aggregate losses with high accuracy even though individual losses are uncertain. Key concepts include moral hazard, where insurance reduces incentives to avoid risk, and adverse selection, where higher-risk individuals are more likely to seek insurance."),
    ("Finance","Risk Management","Value at Risk is a statistical measure estimating the maximum potential loss on a portfolio over a given time horizon at a specified confidence level. For example, a one-day 95 percent VaR of one million dollars means there is a 5 percent chance of losing more than one million dollars in a single day. VaR is widely used by banks and regulators but was criticised for underestimating tail risks before the 2008 crisis."),
    ("Finance","Accounting","Double-entry bookkeeping records every financial transaction as both a debit and a credit, ensuring the accounting equation holds: assets equal liabilities plus equity. The income statement records revenues and expenses over a period. The balance sheet shows assets, liabilities, and equity at a point in time. The cash flow statement tracks actual cash inflows and outflows, distinguishing operating, investing, and financing activities."),
]

MEDICAL_SEED = [
    ("Medicine","Cardiovascular System","The cardiovascular system consists of the heart, blood vessels, and blood. The heart pumps oxygenated blood through arteries to body tissues and returns deoxygenated blood through veins to the lungs for reoxygenation. An average resting heart rate is 60 to 100 beats per minute. Hypertension, or high blood pressure above 130 over 80 mmHg, is a major risk factor for stroke, heart attack, and heart failure."),
    ("Medicine","Cardiovascular System","Atherosclerosis is the accumulation of plaques within arterial walls, narrowing them and reducing blood flow. If a plaque ruptures it can trigger a blood clot that completely blocks an artery, causing a heart attack or stroke. Risk factors include high LDL cholesterol, smoking, hypertension, diabetes, and physical inactivity. Statins lower LDL cholesterol and are among the most prescribed cardiovascular medications."),
    ("Medicine","Respiratory System","The respiratory system facilitates gas exchange: delivering oxygen to the blood and expelling carbon dioxide. Air passes from the nose or mouth through the trachea, bronchi, and bronchioles to the alveoli where gas exchange occurs. Adult lungs contain approximately 480 million alveoli providing about 70 square metres of surface area. Chronic obstructive pulmonary disease, caused mainly by smoking, progressively reduces airflow."),
    ("Medicine","Neurology","A stroke occurs when blood supply to part of the brain is cut off, depriving brain cells of oxygen. Ischaemic strokes from blood clots account for about 87 percent of cases. Haemorrhagic strokes result from ruptured blood vessels. The FAST acronym identifies symptoms: Face drooping, Arm weakness, Speech difficulty, Time to call emergency services. Clot-busting drugs are most effective within 4.5 hours of symptom onset."),
    ("Medicine","Neurology","Alzheimer's disease is the most common form of dementia, accounting for 60 to 80 percent of cases. It is characterised by progressive cognitive decline and memory loss. Pathological hallmarks include amyloid beta plaques and tau neurofibrillary tangles in the brain. Age is the greatest risk factor, with prevalence roughly doubling every five years after 65. No disease-modifying treatments are currently available."),
    ("Medicine","Oncology","Cancer arises from the uncontrolled division of abnormal cells that can invade tissues and spread through blood or lymph in a process called metastasis. Major treatment modalities include surgery, chemotherapy, radiation therapy, targeted therapy, and immunotherapy. Checkpoint inhibitors block proteins cancer cells use to evade immune detection and have shown remarkable results in melanoma and lung cancer."),
    ("Medicine","Endocrinology","Diabetes mellitus is characterised by chronic high blood glucose. Type 1 is an autoimmune destruction of pancreatic beta cells requiring lifelong insulin. Type 2 involves insulin resistance and accounts for 90 to 95 percent of cases. Long-term complications affect the eyes, kidneys, nerves, and cardiovascular system. The global prevalence of diabetes has quadrupled since 1980, driven by rising obesity and physical inactivity."),
    ("Medicine","Infectious Disease","Antibiotics kill or inhibit bacteria through mechanisms including disrupting cell wall synthesis, inhibiting protein synthesis, or blocking DNA replication. They are ineffective against viruses. Antimicrobial resistance, driven by overuse and misuse, is a growing global health threat. The WHO lists antimicrobial resistance as one of the greatest threats to global health, potentially making common infections untreatable."),
    ("Medicine","Infectious Disease","Vaccines stimulate immunity without causing disease. Live-attenuated vaccines use weakened pathogens. Inactivated vaccines use killed pathogens. Subunit vaccines use specific proteins. mRNA vaccines instruct cells to produce a protein that triggers immunity, as used in COVID-19 vaccines. Vaccines are among the most cost-effective public health interventions ever developed, having eradicated smallpox and nearly eliminated polio."),
    ("Medicine","Pharmacology","Pharmacokinetics describes what the body does to a drug through absorption, distribution, metabolism, and excretion. Absorption determines how much drug reaches systemic circulation. Distribution describes spread through body compartments. Metabolism in the liver via cytochrome P450 enzymes transforms drugs into metabolites. Excretion through kidneys removes drugs from the body. These processes determine appropriate dosing intervals and amounts."),
    ("Medicine","Mental Health","Major depressive disorder is characterised by persistent depressed mood, loss of interest, changes in sleep and appetite, fatigue, and difficulty concentrating. It affects approximately 280 million people worldwide. First-line treatments include cognitive-behavioural therapy and selective serotonin reuptake inhibitors. Treatment-resistant cases may respond to electroconvulsive therapy, ketamine infusion, or transcranial magnetic stimulation."),
    ("Public Health","Epidemiology","Epidemiology studies distribution and determinants of health events in populations. Core measures include incidence (rate of new cases), prevalence (proportion with a condition at a point in time), and mortality rates. The basic reproduction number R-naught describes how many people one infected person infects in a susceptible population. Values above 1 mean exponential spread; below 1 means the outbreak dies out."),
    ("Public Health","Nutrition","Essential nutrients the body cannot synthesise include nine essential amino acids, two essential fatty acids, thirteen vitamins, and sixteen minerals. Macronutrients provide energy: carbohydrates, proteins, and fats. Micronutrients including vitamins and minerals are required in small amounts for metabolic functions. Omega-3 fatty acids found in oily fish have documented cardiovascular and anti-inflammatory benefits."),
    ("Public Health","Genetics","The Human Genome Project, completed in 2003, sequenced approximately 3 billion base pairs identifying around 20,000 protein-coding genes. CRISPR-Cas9 gene editing allows precise DNA modification and holds promise for treating genetic disorders including sickle cell disease. Genome-wide association studies identify genetic variants associated with disease risk and have transformed our understanding of complex diseases."),
    ("Public Health","Global Health","Social determinants of health are the conditions in which people are born, grow, live, work, and age, including income, education, employment, housing, and healthcare access. The WHO estimates these factors account for 30 to 55 percent of health outcomes. Health inequalities between and within countries reflect differences in social determinants. Addressing them requires action across sectors well beyond the health system."),
    ("Medicine","Immunology","The immune system defends against pathogens through innate immunity providing immediate non-specific defence and adaptive immunity generating targeted responses. T lymphocytes coordinate adaptive immune responses and directly kill infected cells. B lymphocytes produce antibodies. Immunological memory allows faster, stronger responses to previously encountered pathogens. Autoimmune diseases arise when the immune system attacks the body's own tissues."),
    ("Medicine","Orthopaedics","Osteoporosis is a skeletal disease characterised by reduced bone density and increased fracture risk. It affects an estimated 200 million people worldwide, predominantly postmenopausal women due to reduced oestrogen levels. Risk factors include age, low calcium intake, vitamin D deficiency, physical inactivity, and smoking. Bisphosphonate medications reduce bone resorption and are the first-line pharmacological treatment."),
    ("Medicine","Gastroenterology","The gastrointestinal tract processes food through ingestion, digestion, absorption, and elimination. The small intestine, approximately 6 metres long, is the primary site of nutrient absorption. The gut microbiome, comprising trillions of microorganisms, plays important roles in digestion, immune function, and mental health. Inflammatory bowel disease includes Crohn's disease and ulcerative colitis, both involving chronic immune-mediated gut inflammation."),
    ("Medicine","Renal Medicine","The kidneys filter approximately 180 litres of blood per day, producing about 1.5 litres of urine. They regulate fluid balance, electrolytes, blood pressure, and red blood cell production, and activate vitamin D. Chronic kidney disease affects approximately 10 percent of the global population and is defined by reduced glomerular filtration rate or markers of kidney damage persisting for more than three months."),
    ("Medicine","Ophthalmology","The retina contains two types of photoreceptors: rods, which detect light intensity and enable night vision, and cones, which detect colour and provide detailed central vision. Age-related macular degeneration, affecting the central retina, is the leading cause of vision loss in adults over 50 in high-income countries. Diabetic retinopathy, caused by damage to retinal blood vessels in diabetes, is the leading cause of blindness in working-age adults."),
]

LEGAL_SEED = [
    ("Law","Constitutional Law","Constitutional law governs interpretation of a country's constitution, the supreme legal document establishing governmental framework and fundamental rights. In the United States, the Supreme Court exercises judicial review to invalidate unconstitutional legislation, a power established in Marbury v Madison in 1803. Constitutional courts worldwide similarly safeguard constitutional principles and resolve disputes between branches of government."),
    ("Law","Constitutional Law","The doctrine of separation of powers divides governmental authority among legislative, executive, and judicial branches to prevent concentration of power. Each branch has distinct functions: legislatures make laws, executives enforce them, and courts interpret them. Systems of checks and balances allow each branch to limit the others. The precise division varies significantly across constitutional systems and historical traditions."),
    ("Law","Criminal Law","Criminal law defines conduct prohibited by the state and prescribes punishment for violations. For conviction, prosecution must generally prove beyond reasonable doubt both actus reus (the guilty act) and mens rea (the guilty mind). Most serious crimes require intentional or reckless conduct. Defences include self-defence, insanity, duress, and necessity. Criminal procedure rules protect accused persons throughout investigation, trial, and sentencing."),
    ("Law","Criminal Law","The right to a fair trial is guaranteed by instruments including Article 6 of the European Convention on Human Rights and the Sixth Amendment to the US Constitution. Components include the right to be informed of charges, the right to legal representation, the right to confront witnesses, the presumption of innocence, and the right of appeal. These protections aim to prevent wrongful convictions and arbitrary state power."),
    ("Law","Contract Law","A valid contract requires offer, acceptance, consideration, and intention to create legal relations. An offer is a clear proposal on specific terms. Acceptance must exactly mirror the offer. Consideration is something of value exchanged by each party. Courts will not enforce gratuitous promises lacking consideration unless made as deeds. Contracts may be written, oral, or implied from conduct and course of dealing."),
    ("Law","Contract Law","Breach of contract occurs when a party fails to fulfil obligations without lawful excuse. Remedies include damages putting the innocent party in the position they would have been in had the contract been performed, specific performance ordering the breaching party to perform, and rescission unwinding the contract. The duty to mitigate requires the innocent party to take reasonable steps to reduce their loss."),
    ("Law","Tort Law","Negligence requires establishing a duty of care owed to the claimant, breach of that duty, causation linking the breach to the harm, and damage. The neighbour principle from Donoghue v Stevenson in 1932 established that a duty is owed to those who might foreseeably be affected by one's actions. Contributory negligence by the claimant may reduce but not necessarily eliminate their compensation."),
    ("Law","Intellectual Property","Copyright protects original literary, artistic, and musical works automatically upon creation, typically lasting the creator's lifetime plus 70 years. Patents protect novel non-obvious useful inventions for 20 years in exchange for public disclosure. Trademarks protect brand identifiers and can be renewed indefinitely. Trade secrets protect confidential business information. Intellectual property law balances rewarding innovation with public access to knowledge."),
    ("Law","Company Law","Limited liability separates the personal assets of shareholders from company liabilities. Shareholders can only lose what they invested; creditors cannot pursue personal assets. This principle, established in Salomon v Salomon in 1897, was revolutionary in encouraging investment by limiting personal risk. Directors owe fiduciary duties including acting in the company's best interests and avoiding conflicts of interest."),
    ("Law","Human Rights Law","The Universal Declaration of Human Rights adopted by the United Nations in 1948 proclaims rights including the right to life, freedom from torture, the right to a fair trial, freedom of expression, and the right to education. The European Convention on Human Rights binds 46 Council of Europe member states, with the European Court of Human Rights in Strasbourg adjudicating individual complaints."),
    ("Law","International Law","International law governs relations between states through treaties, customary law arising from consistent state practice, and general principles. Unlike domestic law, there is no global legislature or enforcement body. Compliance relies on reciprocity, reputation, and international institutions. The UN Charter prohibits the use of force except in self-defence or with Security Council authorisation."),
    ("Law","Administrative Law","Administrative law governs activities of government agencies and public bodies, providing mechanisms for judicial review. Courts examine whether public authorities acted lawfully, fairly, and rationally. Grounds for review include illegality (acting outside legal powers), procedural unfairness, and irrationality. Judicial review is crucial for accountability in modern regulatory states without being a general appeal on the merits."),
    ("Law","Employment Law","Employment law governs the relationship between employers and employees through protections including the right to minimum wage, limits on working hours, protection from unfair dismissal, anti-discrimination rights, and collective bargaining rights. Employment contracts, whether written or implied, set terms subject to statutory minimums. The distinction between employees and independent contractors has significant legal and tax consequences."),
    ("Law","Data Protection","The General Data Protection Regulation in force since 2018 is the European Union's comprehensive data protection law. It grants rights to access, rectify, and erase personal data and requires organisations to have a lawful basis for processing. Violations can result in fines of up to 4 percent of global annual turnover. The regulation has become the de facto global standard, influencing laws worldwide."),
    ("Law","Environmental Law","Environmental law encompasses regulations and treaties protecting the natural environment. The Paris Agreement commits nations to limiting global warming to well below 2 degrees Celsius. Domestically, environmental laws regulate air and water pollution, set industrial emission standards, and require environmental impact assessments for major projects. The polluter pays principle holds that those causing environmental damage should bear the costs of remediation."),
    ("Law","Legal Systems","Common law systems, used in England, the United States, and Australia, rely on judicial precedent: higher court decisions bind lower courts in similar cases. Civil law systems, prevalent in continental Europe, codify rules in comprehensive statutes with judges playing interpretive roles. Mixed systems combine elements of both. International commercial arbitration allows parties from different legal traditions to resolve disputes neutrally."),
    ("Law","Evidence Law","Evidence law governs what information may be presented in legal proceedings. The hearsay rule generally excludes out-of-court statements offered to prove the truth of what they assert, subject to numerous exceptions. Privilege protects confidential communications between lawyers and clients, doctors and patients, and spouses from compelled disclosure. The standard of proof determines how convincingly a party must establish its case."),
    ("Law","Family Law","Family law governs marriage, divorce, child custody, and related matters. In divorce proceedings, courts in many jurisdictions consider factors including length of marriage, financial contributions, childcare responsibilities, and future needs when dividing assets. The best interests of the child is the paramount principle in custody disputes, prioritising children's welfare over parental preferences or rights."),
    ("Law","Property Law","Property law governs ownership and use of land and personal property. Land registration systems provide public records of ownership and interests. Easements give the right to use another's land for a specific purpose such as a right of way. Covenants restrict how land may be used and can bind future owners. Adverse possession allows a person in long continuous open use of land to claim ownership if the true owner fails to act."),
    ("Law","Competition Law","Competition law, also called antitrust law, prohibits anticompetitive practices that harm consumers and economic efficiency. Key prohibitions include cartel agreements to fix prices or divide markets, abuse of dominant market position, and mergers that would substantially lessen competition. Regulatory authorities such as the European Commission and US Department of Justice investigate and sanction violations, sometimes imposing multi-billion-euro fines."),
]

PHILOSOPHY_SEED = [
    ("Philosophy","Epistemology","Epistemology is the branch of philosophy concerned with the nature, sources, and limits of human knowledge. The traditional analysis of knowledge as justified true belief was challenged by Edmund Gettier in 1963, who showed that truth and justification can coincide accidentally without constituting genuine knowledge. Foundationalism holds that knowledge rests on basic beliefs; coherentism holds that beliefs are justified by their coherence with other beliefs."),
    ("Philosophy","Epistemology","Scepticism holds that knowledge in certain domains is impossible. Cartesian scepticism asks how we can know our experiences are not products of a deceiving demon or dream. Descartes sought to rebuild knowledge on certain foundations, arriving at cogito ergo sum: I think therefore I am, as the one indubitable truth. Hume's problem of induction argues there is no logical guarantee the future will resemble the past."),
    ("Philosophy","Metaphysics","Metaphysics investigates the fundamental nature of reality including questions about existence, identity, time, causation, and the relationship between mind and matter. The mind-body problem asks how mental states relate to physical brain states. Substance dualism holds mind and body are distinct substances. Physicalism holds mental states are identical to or realised by physical brain states. Functionalism defines mental states by their causal roles."),
    ("Philosophy","Metaphysics","The problem of free will concerns whether human actions are genuinely free or determined by prior causes. Hard determinism holds all events including choices are causally necessitated, leaving no room for free will. Compatibilism, the most widely held view, holds that free will and determinism are compatible: a free action flows from the agent's own desires and reasoning even if causally determined. Libertarian free will requires that some events are genuinely undetermined."),
    ("Philosophy","Ethics","Consequentialism holds that moral rightness is determined entirely by consequences. Utilitarianism, developed by Bentham and Mill, holds the right action produces the greatest happiness for the greatest number. Act utilitarianism evaluates each action individually. Rule utilitarianism evaluates actions by the rules whose general adoption would maximise utility. Critics argue consequentialism can justify intuitively wrong actions if they produce sufficiently good outcomes."),
    ("Philosophy","Ethics","Deontological ethics holds certain actions are intrinsically right or wrong regardless of consequences. Kant's categorical imperative states: act only according to that maxim by which you can at the same time will that it become a universal law. A second formulation requires treating rational agents always as ends in themselves, never merely as means. Kant held that lying is always wrong even if truth-telling would cause harm."),
    ("Philosophy","Ethics","Virtue ethics holds that morality is primarily about character rather than rules or consequences. Aristotle identified virtues including courage, justice, temperance, and practical wisdom as stable dispositions to feel and act appropriately. The virtuous person acts well from genuine moral motivation developed through habituation and moral education. Contemporary virtue ethicists have extended the tradition to applied ethics including medicine and business."),
    ("Philosophy","Political Philosophy","Social contract theory holds that political authority derives from an agreement among individuals to form a society. Hobbes argued that without such a contract life would be nasty, brutish, and short, justifying a powerful sovereign. Locke grounded the contract in natural rights to life, liberty, and property, permitting revolution when governments violate these rights. Rousseau emphasised the general will as the basis of legitimate democratic government."),
    ("Philosophy","Political Philosophy","John Rawls's theory of justice holds that principles should be those rational agents would choose from behind a veil of ignorance, not knowing their social position or talents. He derived two principles: equal basic liberties for all, and social inequalities must benefit the least advantaged (the difference principle). This approach grounds a liberal egalitarian welfare state and remains one of the most influential works in twentieth-century political philosophy."),
    ("Philosophy","Philosophy of Mind","The hard problem of consciousness, articulated by David Chalmers, asks why physical brain processes give rise to subjective experience at all. We can explain functional and behavioural correlates of mental states, but why there is something it is like to undergo these processes remains unexplained by physical accounts. Philosophical zombie thought experiments ask whether beings physically identical to humans but lacking consciousness are conceivable and possible."),
    ("Philosophy","Philosophy of Science","Karl Popper's falsificationism holds that a theory is genuinely scientific only if it could in principle be shown false by empirical observation. This distinguishes science from pseudoscience. Thomas Kuhn's theory of scientific revolutions holds that science proceeds through normal science within a paradigm punctuated by revolutionary paradigm shifts when accumulated anomalies become overwhelming. Lakatos developed the concept of research programmes."),
    ("Philosophy","Logic","Formal logic studies valid patterns of inference. Classical propositional logic uses operators: conjunction (and), disjunction (or), negation (not), and conditional (if-then). Predicate logic extends this to statements about objects using quantifiers: for all and there exists. A valid argument is one where if premises are true, the conclusion must be true. Soundness requires both validity and true premises. Modal logic adds operators for necessity and possibility."),
    ("Philosophy","Applied Ethics","Bioethics addresses moral questions in medicine and healthcare. Key principles include autonomy (respecting patient decision-making), beneficence (acting in patients' best interests), non-maleficence (avoiding harm), and justice (fair distribution of healthcare resources). These principles frequently conflict, requiring careful contextual judgement. Debates about end-of-life care, resource allocation, genetic enhancement, and research ethics are central to bioethics."),
    ("Philosophy","Applied Ethics","Environmental ethics examines moral relations between humans and the natural world. Anthropocentrism holds only humans have intrinsic moral value. Biocentrism extends moral consideration to all living things. Ecocentrism holds ecosystems and species have intrinsic value independent of human uses. Climate ethics addresses questions of intergenerational justice: what obligations do present generations have to future generations regarding climate change."),
    ("Philosophy","Applied Ethics","The ethics of artificial intelligence raises questions about algorithmic bias, accountability, privacy, and the moral status of AI systems. Algorithmic bias occurs when AI systems discriminate against protected groups due to biased training data. Accountability gaps arise when autonomous systems cause harm without clear human responsibility. The long-term risks of artificial general intelligence, including potential loss of human control, are debated by philosophers and AI researchers."),
    ("Philosophy","History of Philosophy","Ancient Greek philosophy laid foundations of Western thought. Socrates developed the dialectical method of questioning to reveal contradictions. Plato's theory of Forms holds that universals such as Beauty and Justice are more real than particular instances. Aristotle rejected Forms, emphasising empirical observation and classification. He made foundational contributions to logic, metaphysics, ethics, biology, and political philosophy that shaped Western thought for two millennia."),
    ("Philosophy","History of Philosophy","The Enlightenment of the 17th and 18th centuries emphasised reason, individual rights, and scientific method as guides to knowledge and social progress. Philosophers including Locke, Voltaire, Rousseau, Kant, and Hume challenged traditional authority and religious dogma. Their ideas influenced the American and French Revolutions, the development of liberalism and democracy, and the scientific and industrial transformations of the modern world."),
    ("Philosophy","Aesthetics","Aesthetics is the branch of philosophy concerned with the nature of beauty, art, and taste. The question of whether beauty is objective (a property of objects) or subjective (a response of observers) has been central since antiquity. Kant held that aesthetic judgements claim universal validity while resting on subjective feeling. Theories of art include imitation theory, expression theory, formalism, and institutional theory, each capturing different aspects of artistic practice."),
    ("Philosophy","Philosophy of Language","Ludwig Wittgenstein's later philosophy introduced language games: diverse rule-governed practices of language use embedded in forms of life. He argued meaning is use: the meaning of a word is determined by how it functions across language games. Private language is impossible because language requires public rules. His earlier Tractatus held that language pictures facts about the world; he rejected this in his later work."),
    ("Philosophy","Existentialism","Existentialism holds that existence precedes essence: humans are not born with a fixed nature but create themselves through choices and actions. Sartre argued we are condemned to be free, bearing the anguish of radical responsibility for our choices without recourse to God, nature, or essence to guide us. Camus explored the absurd: the conflict between human desire for meaning and the universe's silence. Heidegger analysed the structure of human existence as being-in-the-world."),
]

SCIENCE_QA = [
    ("What is the SI unit of force?","newton",["joule","watt","pascal"],"Force is measured in newtons. One newton is defined as the force needed to accelerate a mass of one kilogram at one metre per second squared, consistent with Newton's second law F equals m times a."),
    ("What does E = mc² express?","equivalence of mass and energy",["the law of gravity","conservation of momentum","the uncertainty principle"],"Einstein's equation E equals m times c squared states that mass and energy are interchangeable. A tiny amount of mass corresponds to an enormous amount of energy, the principle behind nuclear reactors and atomic weapons."),
    ("What is the minimum temperature called?","absolute zero at -273.15 degrees Celsius",["0 degrees Celsius","-100 degrees Celsius","-200 degrees Celsius"],"Absolute zero is the lowest possible temperature, 0 Kelvin or -273.15 degrees Celsius. At this point all thermal motion ceases. The third law of thermodynamics states it can be approached but never reached."),
    ("What molecule carries genetic information?","DNA",["RNA","ATP","glucose"],"DNA or deoxyribonucleic acid stores and transmits genetic information in a double helix. The sequence of base pairs encodes instructions for building proteins that carry out all cellular functions."),
    ("What organelle produces most of the cell's ATP?","mitochondria",["ribosome","nucleus","vacuole"],"Mitochondria generate the majority of cellular ATP through cellular respiration. They are called the powerhouses of the cell and contain their own DNA, evidence of their bacterial evolutionary origin."),
    ("How many planets are in the Solar System?","eight",["nine","seven","ten"],"The International Astronomical Union defines eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. Pluto was reclassified as a dwarf planet in 2006."),
    ("What causes earthquakes?","movement of tectonic plates",["volcanic eruptions","ocean currents","meteor impacts"],"Earthquakes result from sudden energy release along geological faults as tectonic plates move. Stress builds and is released abruptly as seismic waves when friction is overcome."),
    ("What is the binary number system?","base-2 using only digits 0 and 1",["base-10","base-8","base-16"],"Binary is a base-2 system using only 0 and 1, mapping to off and on states of electronic transistors. All digital computers store and process data in binary form."),
]

FINANCE_QA = [
    ("What is quantitative easing?","a central bank policy purchasing assets to increase money supply",["raising interest rates","reducing government debt","printing foreign currency"],"Quantitative easing is used when conventional interest rate tools are exhausted. The central bank buys bonds and assets, injecting money to encourage lending, investment, and prevent deflation."),
    ("What does an inverted yield curve signal?","an upcoming economic recession",["strong growth","rising inflation","a stock market rally"],"An inverted yield curve, where short-term rates exceed long-term rates, has preceded every US recession in the past 50 years. It reflects expectations of future rate cuts due to economic weakness."),
    ("What is GDP?","the total value of goods and services produced in a country in a period",["total government spending","value of exports only","total money supply"],"Gross domestic product measures total monetary value of all final goods and services produced within a country's borders in a given period. Real GDP adjusts for inflation to allow time-period comparisons."),
    ("What is comparative advantage?","the ability to produce a good at lower relative opportunity cost than others",["producing the most of a good","having the lowest wages","importing more than exporting"],"Comparative advantage means a country benefits from specialising in goods it produces at the lowest relative opportunity cost and trading for others, raising welfare for all trading parties."),
    ("What is loss aversion?","feeling losses more strongly than equivalent gains",["avoiding all financial decisions","preference for risky investments","maximising short-term profit"],"Loss aversion, identified by Kahneman and Tversky, describes how people experience the pain of a loss roughly twice as intensely as the pleasure of an equivalent gain, leading to irrational financial decisions."),
    ("What is a derivative?","a contract whose value is derived from an underlying asset",["a government savings bond","a type of bank account","retained company earnings"],"A derivative is a financial contract whose value depends on an underlying asset such as a stock, commodity, or interest rate. Common types include futures, options, and swaps, used for hedging and speculation."),
]

MEDICAL_QA = [
    ("What is hypertension?","chronically elevated blood pressure at 130/80 mmHg or above",["a type of infection","low blood pressure","a lung disease"],"Hypertension is the sustained elevation of blood pressure to 130 over 80 mmHg or higher. It is the leading modifiable risk factor for cardiovascular disease and stroke, affecting over a billion adults globally."),
    ("What distinguishes Type 1 from Type 2 diabetes?","Type 1 is autoimmune destruction of insulin cells; Type 2 involves insulin resistance",["Type 1 from diet; Type 2 is genetic","they are the same disease","Type 1 in adults; Type 2 in children"],"Type 1 is an autoimmune disease destroying pancreatic beta cells, requiring lifelong insulin. Type 2 involves insulin resistance and accounts for 90 to 95 percent of cases, closely linked to obesity and inactivity."),
    ("What does FAST stand for in stroke recognition?","Face drooping, Arm weakness, Speech difficulty, Time to call emergency services",["Fever Aches Sweating Tremors","Falls Amnesia Seizures Tingling","Fatigue Anxiety Shortness-of-breath Tachycardia"],"FAST helps identify stroke symptoms quickly. Prompt action is critical because clot-busting treatment is most effective within 4.5 hours of onset. Each minute without treatment causes significant neuron loss."),
    ("What is herd immunity?","when enough people are immune to reduce spread and protect the vulnerable",["everyone recovers from a disease","a vaccine side effect","isolation of infected individuals"],"Herd immunity occurs when a sufficient proportion of a population is immune, reducing transmission so even unvaccinated individuals are protected. The threshold depends on the pathogen's R-naught value."),
    ("What is CRISPR-Cas9?","a gene editing technology for precise DNA modification",["a type of antibiotic","a cancer chemotherapy drug","a diagnostic imaging technique"],"CRISPR-Cas9 uses a guide RNA and the Cas9 protein to cut DNA at specific locations, enabling gene correction, insertion, or deletion. It holds promise for treating genetic diseases including sickle cell disease and certain cancers."),
    ("What are social determinants of health?","non-medical conditions like income, education, and housing that affect health",["genetic factors only","quality of hospital equipment","medications prescribed by doctors"],"Social determinants include income, education, employment, housing, and healthcare access. The WHO estimates they account for 30 to 55 percent of health outcomes, often outweighing clinical care in shaping population health."),
]

LEGAL_QA = [
    ("What are the essential elements of a valid contract?","offer, acceptance, consideration, and intention to create legal relations",["signature, witnesses, notarisation","payment and delivery","written terms and a lawyer"],"A valid contract requires an offer of clear terms, unequivocal acceptance, consideration (value given by each party), and mutual intention to be legally bound. Without all four elements no enforceable contract exists."),
    ("What is the standard of proof in criminal cases?","beyond a reasonable doubt",["balance of probabilities","absolute certainty","clear and convincing evidence"],"In criminal proceedings the prosecution must prove every element of the offence beyond a reasonable doubt, the highest standard in law, reflecting the serious consequences of a criminal conviction."),
    ("What is judicial review?","a court process examining whether public authorities acted lawfully",["an appeal against conviction","a parliamentary vote","a review of a judge's salary"],"Judicial review allows courts to examine decisions of public authorities to ensure they acted within legal powers, followed proper procedures, and made rational decisions. It is a cornerstone of the rule of law."),
    ("What does GDPR protect?","individuals' rights over their personal data",["financial transactions only","cybersecurity systems","government communications"],"The General Data Protection Regulation grants rights to access, correct, and erase personal data and requires organisations to have lawful bases for processing. Violations carry fines up to 4 percent of global annual turnover."),
    ("What is separate legal personality in company law?","a company is a legal person distinct from its owners who have limited liability",["all profits belong to the state","directors bear all debts","shareholders run the company directly"],"Separate legal personality means a company has its own legal identity; shareholders cannot be personally pursued for company debts beyond their investment. This principle underpins modern commercial activity."),
    ("What is mens rea?","the guilty mind or mental element required for criminal liability",["the physical act of committing a crime","a plea of not guilty","a type of prison sentence"],"Mens rea is the mental element of a crime: the intention, knowledge, recklessness, or negligence with which an act is performed. Without the required mental element, criminal liability may not arise even if harm was caused."),
]

PHILOSOPHY_QA = [
    ("What is utilitarianism?","the ethical theory that the right action produces the greatest happiness for the greatest number",["the view that rules are absolute","the belief all actions are equally moral","the idea self-interest is always right"],"Utilitarianism, developed by Bentham and Mill, is a consequentialist theory holding that the correct action maximises total wellbeing. It requires impartially considering the interests of all affected parties."),
    ("What is Kant's categorical imperative?","a universal moral law: act only as you would will everyone to act in the same situation",["a rule to maximise happiness","a command from God","a principle about natural rights"],"Kant's categorical imperative commands unconditional action regardless of consequences. One formulation states: act only according to maxims you could will to be universal laws. Another requires treating persons always as ends, never merely as means."),
    ("What is the hard problem of consciousness?","explaining why physical brain processes give rise to subjective experience",["how the brain controls the body","why humans are conscious but animals are not","measuring intelligence in machines"],"The hard problem, named by Chalmers, asks why physical processes in the brain are accompanied by subjective experience. Even a complete physical description seems to leave open why any experience occurs at all."),
    ("What is Rawls's veil of ignorance?","a thought experiment asking what principles we would choose not knowing our social position",["a metaphor for judicial impartiality","a concept about government secrecy","a method of hiding criminal identity"],"Behind the veil of ignorance, choosing social principles without knowing your social position, Rawls argued rational agents would choose equal basic liberties and arrange inequalities to benefit the least advantaged."),
    ("What is Popper's falsificationism?","the view that scientific theories must be capable of being proven false by evidence",["all scientific theories are false","science needs no evidence","a method of confirming theories"],"Popper held that genuine scientific theories make falsifiable predictions. Theories that can accommodate any outcome are unscientific. Science advances by proposing bold theories and rigorously attempting to refute them."),
    ("What does virtue ethics focus on?","developing good character traits rather than following rules or calculating consequences",["maximising overall happiness","following divine commands","obeying laws of the state"],"Virtue ethics, rooted in Aristotle, holds that morality is about character. Rather than asking what rules to follow, it asks what kind of person to be. Virtues are stable traits developed through practice and habituation."),
]


def build_records(seed, prefix, target=1000):
    base = []
    for i, (domain, title, text) in enumerate(seed):
        base.append({
            "id": f"{prefix}_{i:04d}",
            "source": prefix,
            "domain": domain,
            "title": title,
            "text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
            "license": "Open / Educational",
            "is_augmented": False,
            "generated": datetime.now().isoformat(),
        })
    return expand_to(base, target)

def build_qa(seed, prefix):
    records = []
    cycle = (["train"] * 6 + ["validation"] + ["test"]) * 50
    for i, (q, ans, dist, support) in enumerate(seed):
        records.append({
            "id": f"{prefix}_qa_{i:04d}",
            "source": prefix,
            "split": cycle[i],
            "question": q,
            "correct_answer": ans,
            "distractor_1": dist[0],
            "distractor_2": dist[1],
            "distractor_3": dist[2],
            "support": support,
            "license": "Open / Educational",
            "generated": datetime.now().isoformat(),
        })
    return records


# ══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 1: Dataset Download & Generation")
    print("="*65 + "\n")

    setup_project()
    print()

    # ── Check HuggingFace availability ──────────────────────────────────
    print("Checking HuggingFace Hub connectivity …")
    use_hf = hf_available()
    if use_hf:
        log("HuggingFace Hub reachable — will download real datasets")
    else:
        warn("HuggingFace Hub not reachable — using local high-quality generator")
    print()

    manifest = {
        "project": "RAG Multi-Domain System",
        "generated": datetime.now().isoformat(),
        "source": "huggingface" if use_hf else "local_generator",
        "datasets": [],
    }

    all_snippets = []
    all_qa = []

    # ── SCIENCE ─────────────────────────────────────────────────────────
    print("── Science & Wikipedia " + "─"*42)
    if use_hf:
        try:
            sci_snips = download_wiki_science_hf(2000)
            sci_qa = download_sciq_hf()
        except Exception as e:
            warn(f"HF download failed ({e}), falling back to local")
            sci_snips = build_records(SCIENCE_SEED, "science", 1000)
            sci_qa = build_qa(SCIENCE_QA, "science")
    else:
        sci_snips = build_records(SCIENCE_SEED, "science", 1000)
        sci_qa = build_qa(SCIENCE_QA, "science")

    save_jsonl(sci_snips, RAW_DIR / "science_wiki.jsonl")
    save_jsonl(sci_qa,    RAW_DIR / "science_qa.jsonl")
    all_snippets.extend(sci_snips)
    all_qa.extend(sci_qa)
    manifest["datasets"].append({"name": "science", "snippets": len(sci_snips), "qa": len(sci_qa), "hf_id": "lucadiliello/wiki_snippets_small + allenai/sciq"})
    print()

    # ── FINANCE ─────────────────────────────────────────────────────────
    print("── Financial & Economics " + "─"*40)
    if use_hf:
        try:
            fin_snips = download_finance_hf(1000)
        except Exception as e:
            warn(f"HF download failed ({e}), falling back to local")
            fin_snips = build_records(FINANCE_SEED, "finance", 1000)
    else:
        fin_snips = build_records(FINANCE_SEED, "finance", 1000)
    fin_qa = build_qa(FINANCE_QA, "finance")

    save_jsonl(fin_snips, RAW_DIR / "financial_economics.jsonl")
    save_jsonl(fin_qa,    RAW_DIR / "finance_qa.jsonl")
    all_snippets.extend(fin_snips)
    all_qa.extend(fin_qa)
    manifest["datasets"].append({"name": "finance", "snippets": len(fin_snips), "qa": len(fin_qa), "hf_id": "BeIR/fiqa"})
    print()

    # ── MEDICAL ─────────────────────────────────────────────────────────
    print("── Medical & Health " + "─"*45)
    if use_hf:
        try:
            med_snips = download_medical_hf(1000)
        except Exception as e:
            warn(f"HF download failed ({e}), falling back to local")
            med_snips = build_records(MEDICAL_SEED, "medical", 1000)
    else:
        med_snips = build_records(MEDICAL_SEED, "medical", 1000)
    med_qa = build_qa(MEDICAL_QA, "medical")

    save_jsonl(med_snips, RAW_DIR / "medical_health.jsonl")
    save_jsonl(med_qa,    RAW_DIR / "medical_qa.jsonl")
    all_snippets.extend(med_snips)
    all_qa.extend(med_qa)
    manifest["datasets"].append({"name": "medical", "snippets": len(med_snips), "qa": len(med_qa), "hf_id": "qiaojin/PubMedQA"})
    print()

    # ── LEGAL ───────────────────────────────────────────────────────────
    print("── Legal & Law " + "─"*50)
    if use_hf:
        try:
            leg_snips = download_legal_hf(1000)
        except Exception as e:
            warn(f"HF download failed ({e}), falling back to local")
            leg_snips = build_records(LEGAL_SEED, "legal", 1000)
    else:
        leg_snips = build_records(LEGAL_SEED, "legal", 1000)
    leg_qa = build_qa(LEGAL_QA, "legal")

    save_jsonl(leg_snips, RAW_DIR / "legal_law.jsonl")
    save_jsonl(leg_qa,    RAW_DIR / "legal_qa.jsonl")
    all_snippets.extend(leg_snips)
    all_qa.extend(leg_qa)
    manifest["datasets"].append({"name": "legal", "snippets": len(leg_snips), "qa": len(leg_qa), "hf_id": "coastalcph/lex_glue"})
    print()

    # ── PHILOSOPHY ──────────────────────────────────────────────────────
    print("── Philosophy & Ethics " + "─"*42)
    phil_snips = build_records(PHILOSOPHY_SEED, "philosophy", 1000)
    phil_qa    = build_qa(PHILOSOPHY_QA, "philosophy")

    save_jsonl(phil_snips, RAW_DIR / "philosophy_ethics.jsonl")
    save_jsonl(phil_qa,    RAW_DIR / "philosophy_qa.jsonl")
    all_snippets.extend(phil_snips)
    all_qa.extend(phil_qa)
    manifest["datasets"].append({"name": "philosophy", "snippets": len(phil_snips), "qa": len(phil_qa), "hf_id": "philosophydata/PhilPapers (no HF download)"})
    print()

    # ── COMBINED CORPUS ─────────────────────────────────────────────────
    print("── Building combined corpus " + "─"*37)
    save_jsonl(all_snippets, RAW_DIR / "combined_corpus.jsonl")
    save_jsonl(all_qa,       RAW_DIR / "combined_qa.jsonl")

    # ── MANIFEST ────────────────────────────────────────────────────────
    manifest["total_snippets"] = len(all_snippets)
    manifest["total_qa_pairs"] = len(all_qa)
    manifest["combined_corpus"] = "combined_corpus.jsonl"
    manifest["combined_qa"] = "combined_qa.jsonl"
    with open(RAW_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    log("Manifest saved → manifest.json")

    # ── SUMMARY ─────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  STEP 1 COMPLETE")
    print("="*65)
    print(f"\n  {'Domain':<28} {'Snippets':>10}  {'Q&A pairs':>10}")
    print(f"  {'-'*52}")
    for d in manifest["datasets"]:
        print(f"  {d['name']:<28} {d['snippets']:>10,}  {d['qa']:>10,}")
    print(f"  {'-'*52}")
    print(f"  {'TOTAL':<28} {len(all_snippets):>10,}  {len(all_qa):>10,}")
    print(f"\n  Output folder : {RAW_DIR}")
    print(f"\n  Files created:")
    for f in sorted(RAW_DIR.glob("*.jsonl")):
        size_kb = f.stat().st_size // 1024
        print(f"    {f.name:<40} {size_kb:>5} KB")
    print(f"\n  Next step → python3 src/step2_preprocess.py")
    print("="*65 + "\n")

if __name__ == "__main__":
    main()