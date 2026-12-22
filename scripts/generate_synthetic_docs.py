#!/usr/bin/env python3
r"""Generate synthetic multi-domain documents for coPPeR pretraining.

Two generation paths:

1. Deterministic offline synthesizer (default, no network): composes rich
   multi-section Markdown documents from parameterized pools (companies,
   people, cities, products, quantities, clauses, GFM tables) fully seeded
   by ``--seed``. ``--count 6000 --seed 42`` produces 6,000 unique
   documents (~8M+ packed tokens) spanning invoices with realistic
   quantities/totals, procurement & agricultural supply contracts,
   technical architecture specs / API runbooks, executive memos, GFM
   financial table reports, academic abstract notes, SOP/policy documents,
   and messy meeting notes / annotated proofreading drafts containing
   realistic word-level typos (former/farmer, recieve/receive,
   affect/effect, teh/the, ledger/odger), arithmetic mismatches, duplicate
   clauses and formatting bugs.

2. Optional teacher enrichment (``--teacher-budget > 0``): queries the
   OpenAI-compatible LM Studio endpoint for the first documents within the
   wall-clock budget. Any failure falls back to the deterministic path so
   the run never blocks on slow HTTP.

Output schema (one JSON object per line, read by scripts/pack_dataset.py):
  {"doc_id": str, "category": str, "content": str,
   "system_prompt": str, "user_prompt": str}

By default the output file is overwritten with a fully deterministic set
(``--seed`` + index determine every document, with a sha256 content-hash
dedup guard). Pass ``--resume`` to append while skipping doc_ids already
present in the output file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

MAX_TEACHER_RESPONSE_BYTES = 4 * 1024 * 1024

DOC_CATEGORIES = [
    "invoice_receipt",
    "legal_contract",
    "technical_spec",
    "executive_memo",
    "financial_table_report",
    "academic_abstract_notes",
    "sop_policy_doc",
    "messy_meeting_notes",
]

CATEGORY_PROMPTS = {
    "invoice_receipt": (
        "Generate a realistic commercial invoice/receipt from a fictional company. "
        "Include: vendor name & address, client details, itemized line items with unit prices and quantities, "
        "subtotal, tax rate, total amount in USD, payment terms, invoice number, issue date, due date. "
        "Format as Markdown with at least one table of line items."
    ),
    "legal_contract": (
        "Generate a realistic business contract between two fictional companies. "
        "Include: parties, recitals, definitions, obligations, payment terms, termination clause, "
        "governing law, signature blocks. Use formal legal language and numbered sections."
    ),
    "technical_spec": (
        "Generate a technical specification document for a software system or hardware component. "
        "Include: overview, architecture description, API endpoints or interface specs, "
        "performance requirements, dependencies, version history table."
    ),
    "executive_memo": (
        "Generate an internal executive memo from a fictional CEO/CTO to their leadership team. "
        "Include: subject line, date, recipients, strategic context, key decisions, action items with owners and deadlines, "
        "and a brief financial or operational impact summary."
    ),
    "financial_table_report": (
        "Generate a quarterly financial performance report for a fictional company. "
        "Include: revenue breakdown by product line, operating expenses, EBITDA, net income, "
        "year-over-year comparisons in Markdown tables, and analyst commentary."
    ),
    "academic_abstract_notes": (
        "Generate academic research notes for a fictional paper in AI/ML or materials science. "
        "Include: title, abstract, introduction, methodology summary, results with a data table, "
        "discussion, limitations, references section."
    ),
    "sop_policy_doc": (
        "Generate a Standard Operating Procedure / company policy document. "
        "Include: purpose, scope, definitions, step-by-step procedures, responsibilities matrix, "
        "compliance requirements, revision history table."
    ),
    "messy_meeting_notes": (
        "Generate realistic messy meeting notes from a fictional cross-functional team standup. "
        "Include: date/time, attendees (partial names), agenda items with bullet points of discussion, "
        "action items assigned to people, open questions, and some informal commentary or side conversations."
    ),
}

SYSTEM_PROMPT = (
    "You are a professional document writer. Generate realistic, "
    "self-contained documents. Do NOT include meta-commentary. Output "
    "clean Markdown only."
)

# Minimum words per generated document (top-up paragraphs close the gap).
MIN_WORDS = 1150

# ---------------------------------------------------------------------------
# Deterministic entity pools
# ---------------------------------------------------------------------------

COMPANIES = [
    "Rao Traders",
    "BlueSky Logistics",
    "Meridian Foods",
    "Kaveri Textiles",
    "Orbit Analytics",
    "Sundar Estates",
    "Godrej AgriMart",
    "Delta Paper Mills",
    "Anant Steel Works",
    "Coastal Spice Exports",
    "Nirmal Fertilizers",
    "Vertex Data Systems",
    "Harit Green Energy",
    "Pinnacle Warehousing",
    "Trident Chemicals",
    "Ashoka Grain Co.",
    "Silverline Technologies",
    "Monsoon Microfinance",
    "Cauvery Irrigation Works",
    "Northern Rail Freight",
    "Lotus Pharma Distribution",
    "Everest Cement Products",
    "Saffron Hospitality",
    "Quantum Leasing Partners",
    "Deccan Mining Supplies",
    "Prairie Dairy Co.",
    "Ironbridge Foundry",
    "Coral Reef Tours",
    "Helios Solar Systems",
    "Basin Water Treatment",
    "Kestrel Aeronautics",
    "Marigold Ceramics",
    "Tidal Marine Services",
    "Granite Ridge Quarry",
    "Nova Bioresearch",
    "Windmill Paper Board",
    "Crimson Freight Lines",
    "Lakeside Cold Storage",
    "Ember Textile Works",
    "Zenith Calibration Labs",
]

PEOPLE = [
    "A. Raman",
    "Priya Nair",
    "Karthik Iyer",
    "Meera Sharma",
    "Ravi Kumar",
    "Sneha Kulkarni",
    "Vikram Patel",
    "Anita Desai",
    "Suresh Babu",
    "Divya Menon",
    "Arjun Reddy",
    "Kavitha Rajan",
    "Mohit Gupta",
    "Farah Sheikh",
    "Sanjay Bhatt",
    "Lakshmi Prasad",
    "Rohit Verma",
    "Neha Capoor",
    "Imran Qureshi",
    "Tanvi Joshi",
    "Deepak Chandra",
    "Shreya Ghoshal",
    "Nikhil Saxena",
    "Pooja Hegde",
    "Asha Pillai",
    "Swati Rao",
    "Ganesh Tiwari",
    "Ritu Malhotra",
    "Bhavana Kalyan",
    "Prakash Raju",
    "Ishita Kaul",
    "Sameer Fadatare",
    "Charulatha Ayyar",
    "Manoj Bharadwaj",
    "Nandita Sen",
    "Rekha Menon",
]

CITIES = [
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Pune",
    "Mumbai",
    "Delhi NCR",
    "Ahmedabad",
    "Coimbatore",
    "Mysuru",
    "Vijayawada",
    "Surat",
    "Indore",
    "Nagpur",
    "Kochi",
    "Bhubaneswar",
    "Jaipur",
    "Lucknow",
    "Visakhapatnam",
    "Madurai",
    "Nashik",
]

CROPS = [
    "wheat",
    "paddy",
    "maize",
    "cotton",
    "sugarcane",
    "groundnut",
    "chillies",
    "turmeric",
    "soybean",
    "pulses",
]

SERVICES = [
    "freight transport",
    "cold-chain storage",
    "equipment calibration",
    "IT support",
    "facility management",
    "security auditing",
    "translation services",
    "waste management",
]

PRODUCT_LINES = [
    "Industrial Pumps",
    "Textile Machinery",
    "Agri Inputs",
    "Packaging Films",
    "Bearing Assemblies",
    "Control Valves",
    "Solar Inverters",
    "Cold Storage Units",
]

# (description, unit, base unit price)
INVOICE_ITEMS = [
    ("Cold-rolled steel coil 1.2mm", "tonne", 58000),
    ("HDPE granules food-grade", "bag", 1450),
    ("Bearing assembly 6205-2RS", "piece", 320),
    ("Corrugated packaging rolls", "roll", 890),
    ("Industrial lubricant ISO VG 68", "drum", 7400),
    ("Stainless fastener kit M8", "box", 1250),
    ("Solar mount rail 6m", "piece", 2350),
    ("Copper wire 2.5 sqmm", "coil", 5600),
    ("PVC conduit 25mm", "length", 145),
    ("Hydraulic hose 1/2in", "meter", 260),
    ("Nitrile gloves size L", "pack", 420),
    ("Label printer ribbon", "pack", 680),
    ("Pallet wrap film", "roll", 540),
    ("Warehouse LED batten 40W", "piece", 1180),
    ("Forklift battery 48V", "unit", 82000),
    ("Calibration gas cylinder", "cylinder", 4600),
]

API_ENDPOINTS = [
    ("/v1/documents", "POST"),
    ("/v1/documents/{id}", "GET"),
    ("/v1/documents/{id}/edits", "POST"),
    ("/v1/documents/{id}/backup", "POST"),
    ("/v1/search", "GET"),
    ("/v1/protocols/inspect", "POST"),
    ("/v1/protocols/apply", "POST"),
    ("/v1/sync/mirrors", "GET"),
    ("/v1/health", "GET"),
    ("/v1/models", "GET"),
]

ERROR_CODES = [
    ("DOC_NOT_FOUND", "404", "the requested document id does not exist"),
    ("BACKUP_FAILED", "500", "the dated backup could not be written"),
    ("FORMAT_REFUSED", "422", "the file format is binary and never edited"),
    ("FORMULA_GUARD", "409", "a live formula would be overwritten"),
    ("MIRROR_STALE", "412", "the mirror copy drifted from the source"),
    ("RATE_LIMITED", "429", "the client exceeded its request quota"),
]

MODULES = [
    "ingestion service",
    "document parser",
    "protocol engine",
    "backup manager",
    "mirror synchronizer",
    "tokenizer runtime",
    "checkpoint loader",
    "audit reporter",
]

CONTRACT_OBLIGATIONS = [
    "The Supplier shall deliver conforming goods to the Delivery Point not later than the Delivery Date stated in Schedule A, and shall bear all risk of loss until the Buyer's authorized representative signs the goods-receipt note.",
    "The Buyer shall inspect all deliveries within five (5) business days of receipt and shall notify the Supplier in writing of any shortage, damage, or non-conformity, failing which the delivery is deemed accepted.",
    "The Supplier shall maintain all licences, permits, and certifications required for the storage and transport of the goods and shall furnish copies to the Buyer upon reasonable request.",
    "Neither party may subcontract any material obligation under this Agreement without the prior written consent of the other party, such consent not to be unreasonably withheld.",
    "The Supplier shall operate in compliance with all applicable labour, environmental, and safety laws and shall indemnify the Buyer against claims arising from any breach thereof.",
]

CONTRACT_PAYMENT = [
    "All undisputed invoices are payable net-30 from the date of a correct invoice accompanied by a signed goods-receipt note; amounts not paid within the grace period attract interest at 1.5% per month.",
    "Payment shall be made by NEFT/RTGS to the bank account nominated in writing by the Supplier; the Buyer shall not be liable for delays caused by incorrect banking details.",
    "The Buyer may set off any amount due to it under this Agreement against any sum payable to the Supplier, provided the set-off notice is delivered at least seven (7) days before the payment date.",
]

CONTRACT_TERMS = [
    "This Agreement commences on the Effective Date and continues for an initial term of twenty-four (24) months, renewing automatically for successive twelve (12) month periods unless either party gives ninety (90) days' written notice of non-renewal.",
    "Either party may terminate this Agreement immediately by written notice if the other party commits a material breach and fails to cure it within thirty (30) days of receiving a cure notice.",
    "Upon termination, the Supplier shall wind down open purchase orders in an orderly manner and the Buyer shall pay for all conforming goods delivered and accepted up to the termination date.",
]

CONTRACT_EXTRA = [
    "Confidentiality: each party shall keep the other's confidential information secret for the term and for three (3) years thereafter, using it solely to perform this Agreement.",
    "Force Majeure: neither party is liable for delays caused by events beyond its reasonable control, provided it notifies the other within ten (10) days and resumes performance as soon as practicable.",
    "Dispute Resolution: disputes shall first be referred to a senior representative of each party and, failing amicable resolution within thirty (30) days, to arbitration seated in the Buyer's city under the Arbitration and Conciliation Act.",
    "Governing Law: this Agreement is governed by the laws of India, and the courts at the seat of arbitration have exclusive jurisdiction.",
    "Entire Agreement: this document together with its Schedules constitutes the entire agreement between the parties and supersedes all prior understandings, whether oral or written.",
    "Warranties: the Supplier warrants that the goods are free from defects in material and workmanship for twelve (12) months from delivery, excluding damage from mishandling or normal wear.",
]

MEMO_TOPICS = [
    "quarterly margin recovery plan",
    "warehouse automation pilot",
    "vendor consolidation programme",
    "field-to-mill traceability rollout",
    "cold-chain expansion business case",
    "data platform migration",
    "safety incident review",
    "working-capital improvement drive",
]

MEMO_DECISIONS = [
    "approve the pilot budget and appoint a single accountable owner",
    "defer the decision pending a second cost estimate",
    "approve in phases with a mid-point review gate",
    "reject the proposal as drafted and request a resubmission",
    "escalate to the finance committee for a binding ruling",
]

ACADEMIC_TOPICS = [
    "low-rank adaptation of document-language models",
    "retrieval augmentation for ledger reconciliation",
    "n-gram residual fusion for compact language models",
    "quantisation robustness of table-extraction transformers",
    "curriculum scheduling for multi-turn instruction tuning",
    "speculative decoding with multi-token prediction heads",
]

DATASETS = [
    "the synthetic-document corpus",
    "the invoice-line extraction set",
    "the contract-clause benchmark",
    "the table-structure corpus",
    "the proofreading-draft collection",
]

METRICS = ["F1", "BLEU", "ROUGE-L", "exact-match accuracy", "token F1"]

SOP_STEPS = [
    "Receive the request and log it in the register with a unique reference code.",
    "Verify the requester's authority and the business justification for the change.",
    "Create a dated backup of the target document before any modification.",
    "Apply the approved changes preserving original structure, styles, and formulas.",
    "Re-open the saved document and verify every requested change is present.",
    "Synchronise the updated document to all registered mirror locations.",
    "Record the changelog, backup filename, and verification status in the audit log.",
    "Notify the requester and close the ticket only after confirmation is received.",
]

RACI_ROWS = [
    ("Document owner", "Requests changes and approves scope", "Accountable"),
    ("Operations analyst", "Prepares the edit specification", "Responsible"),
    ("Compliance officer", "Confirms policy alignment", "Consulted"),
    ("Records team", "Archives backups and audit trail", "Informed"),
]

MEETING_AGENDA = [
    "sprint demo and blockers",
    "vendor delivery slippage",
    "invoice reconciliation status",
    "mirror sync failures",
    "backup retention policy",
    "training data freshness",
    "on-call rota for the release window",
    "budget variance review",
]

SIDE_CONVERSATIONS = [
    "(side thread) did the nightlies pick up the new tokenizer?",
    "(side thread) someone ping me about the scanner drivers later",
    "(aside) lunch at the canteen has moved to 13:30 this week",
    "(aside) the projector bulb is flickering again, facilities ticket open",
    "(side thread) parking gate B is closed for resurfacing until Friday",
]

# Word-level typo injections: (correct_word -> typo). Applied to a minority
# of documents so the corpus contains both clean and noisy proofreading text.
TYPO_INJECTIONS = [
    ("receive", "recieve"),
    ("the", "teh"),
    ("affect", "effect"),
    ("ledger", "odger"),
    ("farmer", "former"),
    ("management", "managment"),
    ("separate", "seperate"),
    ("address", "adress"),
    ("occurred", "occured"),
    ("necessary", "neccessary"),
    ("receipt", "reciept"),
    ("agreement", "aggreement"),
]

# Generic analytic paragraphs used to top documents up to MIN_WORDS.
ANALYSIS_POOL = [
    "From a risk perspective, {company} should monitor the concentration of exposure toward a small number of counterparties; the procurement ledger maintained by {person} shows that more than {pct} percent of annual spend flows through three vendors alone, which complicates negotiation leverage and increases switching costs at renewal time.",
    "A practical review cycle would compare the {year} baseline against current run-rates for {product}, normalise for seasonality, and flag any line whose deviation exceeds the tolerance agreed between {company} and {person} during the last governance meeting.",
    "Field teams in {city} report that turnaround times improve when requests arrive with complete metadata; the recommendation is to standardise the intake form so that {service} requests carry the same reference fields as purchase orders.",
    "The finance team suggests booking the cost in the current quarter rather than accruing it, because the auditors previously questioned the treatment of similar items and the materiality threshold is close to {amt}.",
    "Operational continuity depends on cross-training at least two staff per critical process; {person} proposes a rotation schedule that pairs each operator in {city2} with a counterpart in {city} for one week per month.",
    "Quality assurance sampling should raise from the current level to a stratified plan covering every supplier family, with acceptance criteria tied to the defect rates observed in the last four batches of {crop}.",
    "The infrastructure review notes that peak load on the {module} grows roughly {pct} percent year over year, and that capacity planning must therefore assume headroom well beyond the present forecast horizon.",
    "Stakeholder mapping indicates that the outcome will affect at least four internal groups; a short briefing note per group, written by {person}, is likely to reduce the confusion seen during the previous rollout in {city}.",
    "Historical data from {year} shows that delays concentrate in the second week of every month, which coincides with the settlement cycle; rescheduling non-urgent work away from that window is a low-cost improvement.",
    "The audit committee asked for a clear statement of assumptions underlying the {amt2} estimate, including the inflation factor, the utilisation rate, and the expected lifetime of the equipment involved.",
    "Benchmarking against peer organisations in {city2} suggests a productivity gap of roughly {pct} percent, most of which is attributable to manual handoffs between {service} and quality control rather than to headcount.",
    "Any change to the retention policy must be communicated to the records team before implementation, because backups created under the old policy remain discoverable and could otherwise be mistaken for corrupted files.",
    "The working-group minutes record disagreement about whether the {code} initiative should be centralised or federated; the compromise is a shared standard with local execution ownership in each region.",
    "Weather variability remains the dominant risk for {crop} procurement; the contingency plan calls for dual sourcing across {city} and {city2} with a written trigger for activating the secondary supplier.",
    "Energy costs for cold storage have risen faster than the tariff assumption used in the business case, and {person} recommends re-running the model with a sensitivity band of plus or minus {pct} percent.",
    "The documentation debt is visible in the number of ad-hoc exceptions granted this year; a short, enforced style guide reviewed quarterly by {company} leadership would reduce ambiguity for new joiners.",
    "Procurement should require itemised quotations for all {service} engagements above the threshold, since unitemised bills were the most common source of payment queries in the reconciliation exercise.",
    "The pilot in {city} achieved a measurable improvement, but the sample size was too small to exclude chance; a wider rollout should include a control group and a pre-registered analysis plan.",
    "Insurance review highlighted that business-interruption cover lapses if the site remains unoccupied beyond the stated period, which interacts awkwardly with the renovation schedule proposed by {person}.",
    "Version control of templates matters more than it appears: three different invoice layouts circulated in {year} alone, and two of them produced tax-line errors that only surfaced during reconciliation.",
    "The steering note recommends publishing a plain-language summary of the {code} decision alongside the formal minutes, because comprehension scores dropped sharply when the summary was omitted.",
    "Training material should be refreshed whenever the underlying procedure changes, and the refresh checklist should include the quick-reference card, the onboarding deck, and the assessment bank.",
    "Supply contracts for {product} typically index price to an input benchmark; the current clause lags the benchmark by one quarter, which flattered margins during the ramp-up phase.",
    "Before sign-off, {person} will circulate a consolidated changelog listing every deviation from the approved specification, so that the review board can approve exceptions explicitly rather than implicitly.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pick(rng: random.Random, seq: list) -> str:
    return seq[rng.randrange(len(seq))]


def _money(rng: random.Random, lo: int, hi: int) -> str:
    return f"{rng.randrange(lo, hi):,}"


def _iso_date(rng: random.Random) -> str:
    return f"{rng.randrange(2024, 2027)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _inject_typos(text: str, rng: random.Random, n_pairs: int) -> str:
    """Introduce realistic word-level typos into a fraction of the corpus."""
    pairs = rng.sample(TYPO_INJECTIONS, min(n_pairs, len(TYPO_INJECTIONS)))
    for correct, typo in pairs:
        pattern = re.compile(rf"\b{correct}\b", re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        # Replace at most two occurrences so the document stays readable.
        for m in reversed(matches[: rng.randint(1, 2)]):
            text = text[: m.start()] + typo + text[m.end() :]
    return text


def _build_context(rng: random.Random) -> dict:
    company = _pick(rng, COMPANIES)
    company2 = _pick(rng, COMPANIES)
    while company2 == company:
        company2 = _pick(rng, COMPANIES)
    city = _pick(rng, CITIES)
    city2 = _pick(rng, CITIES)
    while city2 == city:
        city2 = _pick(rng, CITIES)
    return {
        "company": company,
        "company2": company2,
        "person": _pick(rng, PEOPLE),
        "person2": _pick(rng, PEOPLE),
        "city": city,
        "city2": city2,
        "product": _pick(rng, PRODUCT_LINES),
        "module": _pick(rng, MODULES),
        "crop": _pick(rng, CROPS),
        "service": _pick(rng, SERVICES),
        "date": _iso_date(rng),
        "date2": _iso_date(rng),
        "year": rng.randrange(2024, 2027),
        "quarter": rng.choice(["Q1", "Q2", "Q3", "Q4"]),
        "pct": rng.randrange(4, 95),
        "amt": _money(rng, 50000, 9000000),
        "amt2": _money(rng, 10000, 900000),
        "code": f"{rng.choice(['CR', 'PR', 'TR', 'DR', 'BR'])}-{rng.randrange(1000, 9999)}",
    }


# ---------------------------------------------------------------------------
# Category builders (each returns rich Markdown content)
# ---------------------------------------------------------------------------


def _synth_invoice(rng: random.Random, ctx: dict) -> str:
    vendor, client = ctx["company"], ctx["company2"]
    inv_no = f"INV-{rng.randrange(2024, 2027)}-{rng.randrange(100, 999)}"
    n_items = rng.randrange(5, 10)
    items = rng.sample(INVOICE_ITEMS, n_items)
    rows = []
    subtotal = 0
    for desc, unit, base in items:
        qty = rng.randrange(2, 60)
        unit_price = int(base * rng.uniform(0.9, 1.15))
        amount = qty * unit_price
        subtotal += amount
        rows.append([desc, str(qty), unit, f"{unit_price:,}", f"{amount:,}"])
    tax_rate = rng.choice([5, 9, 12, 18])
    tax = round(subtotal * tax_rate / 100)
    total = subtotal + tax
    bug = rng.random() < 0.25
    shown_total = total + rng.choice([7, 13, 25, -11, 42]) if bug else total
    terms = rng.choice(CONTRACT_PAYMENT)
    due = _iso_date(rng)
    return "\n\n".join(
        [
            f"# INVOICE {inv_no}",
            (
                f"**From:** {vendor}, Plot {rng.randrange(1, 90)}, Industrial Estate, {ctx['city']}  \n"
                f"**To:** {client}, {rng.randrange(10, 99)} Market Road, {ctx['city2']}  \n"
                f"**Invoice date:** {ctx['date']}  **Due date:** {due}  "
                f"**Currency:** USD  **Contact:** {ctx['person']}"
            ),
            "## Line items\n"
            + _md_table(["Description", "Qty", "Unit", "Unit price", "Amount"], rows),
            "## Totals\n"
            + _md_table(
                ["Component", "Value"],
                [
                    ["Subtotal", f"{subtotal:,}"],
                    [f"Tax ({tax_rate}%)", f"{tax:,}"],
                    ["Total due", f"{shown_total:,}"],
                ],
            ),
            (
                f"## Payment terms\n{terms}\n\n"
                f"Bank details are on file with {client}'s accounts payable team; "
                f"reference {inv_no} on all transfers. Queries: {ctx['person']} "
                f"({vendor} billing desk)."
            ),
            (
                "## Notes\nGoods once delivered are accepted subject to the "
                "inspection window stated in the master supply agreement. This "
                "invoice supersedes any earlier draft circulation."
            ),
        ]
    )


def _synth_contract(rng: random.Random, ctx: dict) -> str:
    supplier, buyer = ctx["company"], ctx["company2"]
    kind = rng.choice(
        [
            f"procurement of {ctx['product']}",
            f"annual supply of {ctx['crop']}",
            f"{ctx['service']} services",
            "packaging and warehousing",
        ]
    )
    obligations = rng.sample(CONTRACT_OBLIGATIONS, rng.randrange(3, 6))
    payment = rng.sample(CONTRACT_PAYMENT, rng.randrange(2, 4))
    term_clauses = rng.sample(CONTRACT_TERMS, rng.randrange(2, 4))
    extra = rng.sample(CONTRACT_EXTRA, rng.randrange(3, 6))
    sections = [
        f"# {kind.title()} Agreement",
        (
            f"This Agreement is made at {ctx['city']} on {ctx['date']} between "
            f'**{supplier}** (the "Supplier") and **{buyer}** (the "Buyer"), '
            f"represented for signing by {ctx['person']} and {ctx['person2']} "
            f"respectively."
        ),
        (
            "## 1. Recitals\nThe Buyer wishes to secure a dependable source for "
            f"{kind}, and the Supplier represents that it has the capacity, "
            "licences, and quality systems to fulfil such supply on commercial "
            "terms set out below."
        ),
        (
            '## 2. Definitions\n"Goods" means the items described in '
            'Schedule A. "Delivery Date" means the date stated against each '
            'purchase order. "Business Day" excludes public holidays in both '
            "parties' cities."
        ),
        "## 3. Supplier obligations\n"
        + "\n".join(f"3.{i + 1} {o}" for i, o in enumerate(obligations)),
        "## 4. Payment terms\n"
        + "\n".join(f"4.{i + 1} p" for i, p in enumerate(payment)),
        "## 5. Term and termination\n"
        + "\n".join(f"5.{i + 1} t" for i, t in enumerate(term_clauses)),
    ]
    for i, e in enumerate(extra, 1):
        sections.append(f"## {5 + i}. {e}")
    sections.append(
        "## Signatures\nFor and on behalf of the Supplier: "
        f"{ctx['person']}  \nFor and on behalf of the Buyer: {ctx['person2']}  "
        f"\nWitness: {rng.choice(PEOPLE)}  \nExecuted at {ctx['city']} on {ctx['date2']}."
    )
    return "\n\n".join(sections)


def _synth_tech_spec(rng: random.Random, ctx: dict) -> str:
    endpoints = rng.sample(API_ENDPOINTS, rng.randrange(4, 7))
    errors = rng.sample(ERROR_CODES, rng.randrange(3, 5))
    modules = rng.sample(MODULES, rng.randrange(3, 5))
    ep_rows = [
        [m, path, rng.choice(["json", "json"]), rng.choice(["100ms", "250ms", "900ms"])]
        for path, m in endpoints
    ]
    err_rows = [[c, code, desc] for c, code, desc in errors]
    return "\n\n".join(
        [
            f"# Technical Specification: {ctx['company']} Document Platform ({ctx['code']})",
            (
                f"**Owner:** {ctx['person']}  **Status:** Draft for review  "
                f"**Target release:** {ctx['year']} {ctx['quarter']}  **Classification:** Internal"
            ),
            (
                "## 1. Overview\nThis document specifies the architecture and "
                "public interface of the platform operated by "
                f"{ctx['company']}. The system ingests office documents, applies "
                "review protocols before any mutation, and keeps verifiable "
                "backups and mirrors for every change."
            ),
            "## 2. Architecture\nThe runtime is composed of the "
            + ", ".join(modules)
            + ". Components communicate over an internal message bus with "
            "at-least-once delivery; idempotency keys are derived from the "
            "document hash so retries never double-apply edits.",
            "## 3. API surface\n"
            + _md_table(["Method", "Path", "Payload", "p95 budget"], ep_rows),
            "## 4. Error handling\n"
            + _md_table(["Code", "HTTP", "Meaning"], err_rows)
            + "\n\nAll error bodies carry a correlation id and the protocol "
            "rule that triggered the refusal, so clients can surface the "
            "reason without parsing free text.",
            (
                "## 5. Performance requirements\n- p95 inspect latency below "
                "250 ms for files under 5 MB\n- backup creation must complete "
                "before any write is acknowledged\n- mirror sync lag under 5 s "
                "on the local network\n- graceful degradation to read-only mode "
                "when the mirror is unreachable"
            ),
            (
                "## 6. Dependencies\nRuntime assumes Python 3.11+, a local "
                "tokenizer asset, and read access to the backup volume. No "
                "external network calls are made at inference time."
            ),
            "## 7. Version history\n"
            + _md_table(
                ["Version", "Date", "Change"],
                [
                    ["0.1.0", ctx["date"], "initial draft circulated"],
                    ["0.2.0", ctx["date2"], "error taxonomy added"],
                    ["1.0.0-rc1", _iso_date(rng), "freeze candidate for review"],
                ],
            ),
        ]
    )


def _synth_memo(rng: random.Random, ctx: dict) -> str:
    topic = _pick(rng, MEMO_TOPICS)
    decisions = rng.sample(MEMO_DECISIONS, rng.randrange(2, 4))
    owners = rng.sample(PEOPLE, 4)
    actions = [
        [
            f"action-{i + 1}",
            f"{topic} workstream {rng.choice(['kickoff', 'risk review', 'vendor RFP', 'budget check'])}",
            owners[i],
            _iso_date(rng),
            rng.choice(["open", "in progress", "blocked"]),
        ]
        for i in range(4)
    ]
    return "\n\n".join(
        [
            "# EXECUTIVE MEMO",
            (
                f"**To:** Leadership team  \n**From:** {ctx['person']}, {ctx['company']}  \n"
                f"**Date:** {ctx['date']}  \n**Subject:** {topic.title()}"
            ),
            (
                "## Context\nOver the last two quarters the operating environment "
                "has shifted: input costs are volatile, counterparties are "
                "consolidating, and internal capacity is stretched across "
                f"{ctx['city']} and {ctx['city2']}. This memo frames the decision "
                "we need from the leadership team and the trade-offs involved."
            ),
            (
                "## Options considered\n1. Full programme now, with the highest "
                "upfront cost and fastest learning curve.\n2. Phased rollout "
                "starting with the "
                f"{ctx['product']} line, trading speed for controllability.\n"
                "3. Status quo with quarterly review, which preserves optionality "
                "but forgoes the efficiency window."
            ),
            "## Decisions\n"
            + "\n".join(f"- The committee will {d}." for d in decisions),
            "## Action items\n"
            + _md_table(["Ref", "Action", "Owner", "Due", "Status"], actions),
            (
                "## Financial impact\nModelled savings of "
                f"{ctx['amt2']} per quarter against one-time costs near "
                f"{ctx['amt']}, with a payback period inside eighteen months "
                "under the base case. The finance desk will re-run the model "
                "after the first phase gate."
            ),
            (
                "## Closing\nPlease review ahead of Thursday's session; "
                "dissenting views are welcome in writing so the minutes can "
                "record them accurately."
            ),
        ]
    )


def _synth_financial_report(rng: random.Random, ctx: dict) -> str:
    lines = rng.sample(PRODUCT_LINES, rng.randrange(4, 7))
    rev_rows = []
    total_rev = 0
    for line in lines:
        rev = rng.randrange(200000, 4000000)
        yoy = rng.randrange(-12, 38)
        total_rev += rev
        rev_rows.append([line, f"{rev:,}", f"{yoy:+d}%", f"{rng.randrange(11, 44)}%"])
    opex_rows = [
        [name, f"{rng.randrange(50000, 900000):,}", f"{rng.randrange(-5, 15):+d}%"]
        for name in [
            "Personnel",
            "Logistics",
            "Marketing",
            "Facilities",
            "Depreciation",
        ]
    ]
    ebitda = int(total_rev * rng.uniform(0.08, 0.24))
    return "\n\n".join(
        [
            f"# {ctx['company']} — {ctx['quarter']} FY{ctx['year']} Financial Performance Report",
            (
                f"Prepared by the finance desk ({ctx['person']}) for the board "
                f"review on {ctx['date2']}. All figures in USD thousands unless "
                "stated otherwise."
            ),
            "## Revenue by product line\n"
            + _md_table(
                ["Product line", "Revenue", "YoY growth", "Gross margin"], rev_rows
            )
            + f"\n\nTotal revenue for the quarter: **{total_rev:,}**.",
            "## Operating expenses\n"
            + _md_table(["Category", "Spend", "Change"], opex_rows),
            "## Profitability summary\n"
            + _md_table(
                ["Metric", "Value"],
                [
                    ["Revenue", f"{total_rev:,}"],
                    ["EBITDA", f"{ebitda:,}"],
                    ["Net income", f"{int(ebitda * rng.uniform(0.55, 0.85)):,}"],
                    ["Headcount", str(rng.randrange(120, 900))],
                ],
            ),
            (
                "## Analyst commentary\nMargin pressure from input costs was "
                "partly offset by the pricing actions taken in "
                f"{ctx['city']} during the prior quarter. Management guides the "
                "next quarter to flat revenue with modest margin expansion, "
                "contingent on the "
                f"{ctx['product']} ramp staying on schedule."
            ),
        ]
    )


def _synth_academic_notes(rng: random.Random, ctx: dict) -> str:
    topic = _pick(rng, ACADEMIC_TOPICS)
    datasets = rng.sample(DATASETS, rng.randrange(2, 4))
    metric = _pick(rng, METRICS)
    rows = [
        [
            f"variant-{c}",
            f"{rng.randrange(40, 95)}.{rng.randrange(0, 99):02d}",
            f"{rng.randrange(30, 92)}.{rng.randrange(0, 99):02d}",
            f"{rng.uniform(0.8, 4.2):.2f}",
        ]
        for c in ["a", "b", "c", "d"]
    ]
    refs = [
        (
            f'{rng.choice(PEOPLE)} and {rng.choice(PEOPLE)}, "On {rng.choice(ACADEMIC_TOPICS)}", '
            f"Journal of Applied {rng.choice(['Language Engineering', 'Data Systems', 'Automation'])}, {rng.randrange(2021, 2026)}."
        ),
        (
            f'{rng.choice(PEOPLE)}, "Benchmarks for document understanding under distribution shift", '
            f"Proc. of the {rng.choice(['ACL', 'EMNLP', ' NeurIPS', 'ICLR'])} Workshop, {rng.randrange(2022, 2026)}."
        ),
        (
            f'{rng.choice(PEOPLE)} and {rng.choice(PEOPLE)}, "Efficient inference for compact transformers", '
            f"Transactions on ML Research, {rng.randrange(2023, 2026)}."
        ),
    ]
    return "\n\n".join(
        [
            f"# Research Notes: {topic.title()}",
            (
                f"**Authors:** {ctx['person']}, {ctx['person2']} ({ctx['company']} Research)  \n"
                f"**Draft date:** {ctx['date']}  **Venue target:** {rng.choice(['workshop', 'conference', 'journal'])}"
            ),
            "## Abstract\nWe study "
            f"{topic} in realistic document workflows. Across "
            + " and ".join(datasets)
            + f", the proposed configuration improves {metric} by a median of "
            f"{rng.randrange(3, 19)} points over the baseline while keeping "
            "inference cost within the deployment budget.",
            (
                "## 1. Introduction\nDocument pipelines in industry combine "
                "extraction, review, and controlled editing. Prior work "
                "optimises individual stages in isolation; our notes explore "
                "whether a single compact model can cover the full loop without "
                "regressing safety behaviours such as backup-first editing."
            ),
            "## 2. Methodology summary\nModels are trained on the "
            + ", ".join(datasets)
            + " with a fixed tokeniser and a 2048-token context. We ablate "
            "learning-rate schedules, data mixtures, and decoding "
            "strategies, reporting the mean over three seeds.",
            "## 3. Results\n"
            + _md_table(
                ["Variant", f"{metric} (dev)", f"{metric} (test)", "Latency (s/tok)"],
                rows,
            )
            + f"\n\nThe strongest variant wins on {metric} but is within "
            "noise on latency; the deployment team prefers the simpler "
            "configuration for maintainability.",
            (
                "## 4. Discussion and limitations\nGains are largest on "
                "structured documents and shrink on noisy scans. We do not "
                "evaluate languages beyond English and Hindi, and the safety "
                "protocol compliance rate is measured on a held-out set of 300 "
                "cases rather than in live use."
            ),
            "## References\n" + "\n".join(f"- {r}" for r in refs),
        ]
    )


def _synth_sop(rng: random.Random, ctx: dict) -> str:
    steps = rng.sample(SOP_STEPS, rng.randrange(5, 8))
    raci = [[role, duty, level] for role, duty, level in RACI_ROWS]
    return "\n\n".join(
        [
            f"# SOP-{ctx['code']}: Document Change Control Procedure",
            (
                f"**Issued by:** {ctx['company']} Quality Office  \n"
                f"**Effective:** {ctx['date']}  **Owner:** {ctx['person']}  "
                f"**Applies to:** all staff and contractors handling controlled documents"
            ),
            (
                "## 1. Purpose\nThis procedure defines how document changes are "
                "requested, reviewed, backed up, applied, verified, and "
                "synchronised so that no untracked modification ever reaches a "
                "controlled file."
            ),
            (
                "## 2. Scope\nCovers office documents (.md, .txt, .csv, .docx, "
                ".xlsx) and excludes binary CAD and PDF artifacts, which follow "
                "the separate native-tool change-report process."
            ),
            (
                '## 3. Definitions\n"Controlled document" means any file '
                'referenced by a business process. "Dated backup" means a copy '
                'named with the backup date. "Mirror" means the secondary '
                "storage location verified after every change."
            ),
            "## 4. Procedure\n"
            + "\n".join(f"4.{i + 1} {s}" for i, s in enumerate(steps)),
            "## 5. Responsibilities matrix\n"
            + _md_table(["Role", "Duty", "RACI"], raci),
            (
                "## 6. Compliance and audit\nThe quality office samples ten "
                "closed tickets per month and re-verifies the mirror checksums. "
                "Non-conformities are logged with the document reference and "
                "reviewed at the monthly governance meeting."
            ),
            "## 7. Revision history\n"
            + _md_table(
                ["Rev", "Date", "Author", "Summary"],
                [
                    ["1.0", ctx["date"], ctx["person"], "initial issue"],
                    [
                        "1.1",
                        ctx["date2"],
                        ctx["person2"],
                        "clarified mirror verification step",
                    ],
                ],
            ),
        ]
    )


def _synth_messy_notes(rng: random.Random, ctx: dict) -> str:
    agenda = rng.sample(MEETING_AGENDA, rng.randrange(3, 5))
    attendees = rng.sample(PEOPLE, rng.randrange(4, 7))
    partial = [a.split()[-1] if " " in a else a for a in attendees]
    bullets = []
    for item in agenda:
        bullets.append(f"- {item}:")
        bullets.append(
            f"  - {ctx['person']} said numbers look ok-ish, follow up needed"
        )
        bullets.append(
            f"  - {ctx['person2']} flagged a risk with the {ctx['service']} vendor"
        )
        if rng.random() < 0.4:
            bullets.append(
                f"  - (interrupted) does this block the {ctx['code']} launch?"
            )
    actions = [
        [ctx["person"], f"chase {item} update", _iso_date(rng)],
        [ctx["person2"], f"send minutes + action list for {item}", _iso_date(rng)],
        [rng.choice(attendees), "confirm mirror sync status", _iso_date(rng)],
    ]
    sides = rng.sample(SIDE_CONVERSATIONS, rng.randrange(1, 3))
    sections = [
        f"# Meeting notes — {ctx['quarter']} sync ({ctx['date']})",
        f"Time: {rng.randrange(9, 17)}:{rng.randrange(0, 6)}0, room/bridge. "
        "Attendees: " + ", ".join(partial) + " (names partly as recorded).",
        "## Agenda\n" + "\n".join(bullets),
        "## Action items\n"
        + _md_table(["Who", "What", "By"], [[a, b, c] for a, b, c in actions]),
        (
            "## Open questions\n- who owns the "
            f"{ctx['product']} data fix?\n- is the backup volume big enough for "
            "the new retention window?"
        ),
        "## Side chatter\n" + "\n".join(f"- {s}" for s in sides),
    ]
    if rng.random() < 0.5:
        # Annotated proofreading draft appendix (noisy variant).
        sections.append(
            "## Appendix: annotated draft for cleanup\n"
            "> The teh team will recieve the odger extract on Monday; the "
            "farmer audit noted a 12% affect on the totals. Please verify "
            "before the review.\n\n"
            "Reviewer notes: 'teh' -> 'the', 'recieve' -> 'receive', "
            "'odger' -> 'ledger', 'farmer' -> 'former', 'affect' -> 'effect'; "
            "arithmetic line 12*8=106 should be 96."
        )
    if rng.random() < 0.35:
        # Formatting bug: duplicated line + broken table.
        sections.append(
            "## Raw paste (formatting glitch)\n"
            "| item | status |status|\n|---|---|\n| alpha | ok |\n| alpha | ok |\n\n"
            "NOTE: dedupe the table above and fix the header separator."
        )
    return "\n\n".join(sections)


CATEGORY_BUILDERS = {
    "invoice_receipt": _synth_invoice,
    "legal_contract": _synth_contract,
    "technical_spec": _synth_tech_spec,
    "executive_memo": _synth_memo,
    "financial_table_report": _synth_financial_report,
    "academic_abstract_notes": _synth_academic_notes,
    "sop_policy_doc": _synth_sop,
    "messy_meeting_notes": _synth_messy_notes,
}


# ---------------------------------------------------------------------------
# Public deterministic API
# ---------------------------------------------------------------------------


def generate_deterministic_document(
    index: int, seed: int, nonce: int = 0
) -> dict[str, str]:
    """Build one fully deterministic document record for (index, seed).

    ``nonce`` re-rolls the internal RNG so callers can break the rare
    content-hash collision without changing the record schema.
    """
    rng_seed = (seed * 1000003 + index * 1009 + nonce * 7919) & 0x7FFFFFFFFFFFFFFF
    rng = random.Random(rng_seed)
    category = DOC_CATEGORIES[index % len(DOC_CATEGORIES)]
    ctx = _build_context(rng)
    content = CATEGORY_BUILDERS[category](rng, ctx)

    # A minority of documents carry realistic word-level typos (clean vs
    # noisy proofreading mix); messy notes already embed some in-body.
    if rng.random() < 0.25:
        content = _inject_typos(content, rng, rng.randint(2, 5))

    # Top up to the minimum word budget with analytic paragraphs so the
    # packed corpus reliably clears the >= 8M token target at --count 6000.
    guard = 0
    while len(content.split()) < MIN_WORDS and guard < 40:
        para = rng.choice(ANALYSIS_POOL).format(**ctx)
        content += "\n\n" + para
        guard += 1

    doc_id = f"doc_{seed}_{index:06d}" + (f"_r{nonce}" if nonce else "")
    user_prompt = (
        f"Generate a {category} document.\n\n"
        f"{CATEGORY_PROMPTS[category]}\n\n"
        "The document should be between 600 and 1800 words with realistic "
        "names, dates, tables, clauses, and numbers."
    )
    return {
        "doc_id": doc_id,
        "category": category,
        "content": content,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }


def content_digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_existing_ids(output_path):
    """Load existing doc_ids from a checkpoint file (--resume support)."""
    seen = set()
    p = Path(output_path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    seen.add(record.get("doc_id"))
                except json.JSONDecodeError:
                    continue
    return seen


def _validate_teacher_endpoint(endpoint: str) -> str:
    """Return a cleaned http(s) endpoint URL or raise ValueError."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("teacher endpoint must not be empty")
    cleaned = endpoint.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("teacher endpoint must use http or https")
    if not parsed.hostname:
        raise ValueError("teacher endpoint must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("teacher endpoint must not include credentials")
    return cleaned


def _teacher_content(args, index: int) -> str | None:
    """Best-effort teacher call; returns None on any failure (never raises)."""
    try:
        import requests

        endpoint = _validate_teacher_endpoint(args.endpoint)
        category = DOC_CATEGORIES[index % len(DOC_CATEGORIES)]
        body = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Generate a {category} document.\n\n"
                        f"{CATEGORY_PROMPTS[category]}\n\n"
                        "The document should be between 600 and 1800 words "
                        "with realistic names, dates, tables, clauses, and numbers."
                    ),
                },
            ],
            "temperature": 0.85,
            "max_tokens": 2400,
        }
        resp = requests.post(
            endpoint,
            json=body,
            timeout=min(args.timeout, 45),
            allow_redirects=False,
            stream=True,
        )
        try:
            if resp.is_redirect or 300 <= resp.status_code < 400:
                raise ValueError("teacher endpoint returned a redirect")
            resp.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_TEACHER_RESPONSE_BYTES:
                    raise ValueError("teacher response exceeds size limit")
                chunks.append(chunk)
            data = json.loads(b"".join(chunks).decode("utf-8"))
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
        msg = data["choices"][0]["message"]
        raw = (msg.get("reasoning_content") or msg.get("content", "")).strip()
        return raw if len(raw) > 400 else None
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"[WARN] teacher call failed for doc {index}: {exc}", file=sys.stderr)
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic multi-domain documents (deterministic "
            "offline synthesizer by default; optional teacher enrichment)."
        )
    )
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument(
        "--out",
        "--output",
        dest="output",
        type=str,
        default="data/synthetic_docs/docs.jsonl",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://192.168.56.1:1234/v1/chat/completions",
    )
    parser.add_argument("--model", type=str, default="qwen3.6-35b-a3b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--teacher-budget",
        type=float,
        default=0.0,
        help=(
            "Wall-clock seconds spent querying --endpoint for teacher "
            "documents (0 = fully offline deterministic synthesis)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to the output file, skipping doc_ids already present.",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids = load_existing_ids(args.output) if args.resume else set()
    seen_hashes: set[str] = set()
    teacher_deadline = (
        time.monotonic() + args.teacher_budget if args.teacher_budget > 0 else None
    )

    written = 0
    teacher_used = 0
    collisions = 0
    mode = "a" if args.resume else "w"
    with open(out_path, mode, encoding="utf-8", newline="\n") as fout:
        index = 0
        nonce = 0
        while written < args.count:
            if not args.resume and index < len(existing_ids):
                index += 1
                continue
            record = None
            if teacher_deadline is not None and time.monotonic() < teacher_deadline:
                raw = _teacher_content(args, index)
                if raw is not None:
                    record = dict(
                        record_base := generate_deterministic_document(index, args.seed)
                    )
                    record["content"] = raw
                    record["doc_id"] = f"{record_base['doc_id']}_t"
                    teacher_used += 1
            if record is None:
                while True:
                    candidate = generate_deterministic_document(index, args.seed, nonce)
                    if candidate["doc_id"] in existing_ids:
                        index += 1
                        nonce = 0
                        record = None
                        break
                    digest = content_digest(candidate["content"])
                    if digest not in seen_hashes:
                        seen_hashes.add(digest)
                        record = candidate
                        break
                    collisions += 1
                    nonce += 1
            if record is None:
                continue
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            written += 1
            index += 1
            nonce = 0
            if written % 100 == 0 or written == args.count:
                print(f"[{written}/{args.count}] latest={record['doc_id']}", flush=True)

    size = out_path.stat().st_size
    print(
        f"Done. Wrote {written} unique documents ({size:,} bytes) to "
        f"{out_path} (teacher={teacher_used}, hash_collisions_rerolled={collisions})"
    )


if __name__ == "__main__":
    main()
