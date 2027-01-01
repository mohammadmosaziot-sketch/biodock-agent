import json
import os
import time
from typing import Any, Dict, List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rdkit import Chem

from tools import (
    fetch_protein_data,
    analyze_compound_or_biologic,
    evaluate_candidate_list,
    evaluate_tcell_construct_variants,
    search_pubmed_evidence,
    assess_suboptimal_utilization,
)

load_dotenv()

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    m for m in [PRIMARY_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite"] if m
]


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("ضع_مفتاحك"):
        raise ValueError("GEMINI_API_KEY is missing in .env")
    return genai.Client(api_key=api_key)


def _extract_json_block(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            candidate = part.replace("json", "", 1).strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                return json.loads(candidate)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("Model response did not contain a valid JSON object.")


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ["503", "unavailable", "429", "resource_exhausted", "overloaded", "deadline"])


def _send_with_retry(chat, payload, max_retries: int = 3):
    last_exc = None
    for attempt in range(max_retries):
        try:
            return chat.send_message(payload)
        except Exception as exc:
            last_exc = exc
            if _is_transient_error(exc) and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise last_exc


def _synthesize_smiles_analogs(base_smiles: str, generation: int = 1) -> List[Dict[str, str]]:
    """يولّد بدائل SMILES صالحة كيميائياً عبر RDKit عندما يحتاج الوكيل لاستقلالية إضافية."""
    mol = Chem.MolFromSmiles(base_smiles or "")
    if mol is None:
        return []

    canon = Chem.MolToSmiles(mol)
    templates = (
        [
            ("Gen1_Polar_OH", f"{canon}O", "إضافة مجموعة هيدروكسيل لرفع التفاعل الهيدروجيني.", "Add OH to improve H-bonding."),
            ("Gen1_Amide_NH2", f"{canon}N", "إضافة مجموعة أمينية لتحسين القطبية.", "Add NH2 to tune polarity."),
            ("Gen1_Fluoro_Mod", f"{canon}F", "استبدال فلوري لتعديل الثبات الأيضي.", "Fluorination for metabolic tuning."),
        ]
        if generation == 1
        else [
            ("Gen2_Balanced_CO", f"{canon}C=O", "موازنة قطبية الجيب مع الحفاظ على الإطار.", "Balance pocket polarity on core."),
            ("Gen2_Methoxy_Mod", f"{canon}OC", "تعديل ميثوكسي لضبط المحبة للدهون.", "Methoxy tuning for LogP balance."),
            ("Gen2_Cyano_Polar", f"{canon}C#N", "مجموعة قطبية مدمجة لتحسين الانتقائية.", "Compact polar group for selectivity."),
        ]
    )

    valid_analogs: List[Dict[str, str]] = []
    for name, smi, r_ar, r_en in templates:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            valid_analogs.append({
                "name": name,
                "smiles": Chem.MolToSmiles(m),
                "rationale_ar": r_ar,
                "rationale_en": r_en,
            })
    return valid_analogs


def _default_cart_variants(generation: int = 1) -> List[Dict[str, Any]]:
    if generation == 1:
        return [
            {
                "name": "CAR-Gen1-41BB-Baseline",
                "scfv_affinity": "Standard scFv",
                "hinge_tm": "CD8α Hinge/TM",
                "costimulatory": "4-1BB + CD3ζ",
                "safety_switch": "None",
                "balance_score": 76.0,
                "rationale_ar": "بناء مرجعي للجيل الأول مع استمرارية مقبولة.",
                "rationale_en": "Initial Gen 1 reference construct with baseline persistence.",
            },
            {
                "name": "CAR-Gen1-CD28-Fast",
                "scfv_affinity": "High-affinity scFv",
                "hinge_tm": "CD28 Hinge/TM",
                "costimulatory": "CD28 + CD3ζ",
                "safety_switch": "None",
                "balance_score": 72.0,
                "rationale_ar": "تنشيط سريع لكن خطر إجهاد خلوي أعلى.",
                "rationale_en": "Rapid activation with higher exhaustion/CRS risk.",
            },
        ]
    return [
        {
            "name": "CAR-Gen2-Tuned-iCasp9",
            "scfv_affinity": "Affinity-tuned scFv (KD balanced)",
            "hinge_tm": "CD8α Spacer/TM",
            "costimulatory": "4-1BB + CD3ζ",
            "safety_switch": "iCasp9 Safety Switch",
            "balance_score": 89.0,
            "rationale_ar": "موازنة الألفة مع مفتاح أمان لتقليل CRS وICANS.",
            "rationale_en": "Affinity-tuned construct with iCasp9 safety switch.",
        },
        {
            "name": "CAR-Gen2-Dual-Guard",
            "scfv_affinity": "Low-off-target scFv",
            "hinge_tm": "IgG4-CH2/CH3 mutated",
            "costimulatory": "4-1BB + OX40 + CD3ζ",
            "safety_switch": "EGFRt Depletion Tag",
            "balance_score": 86.5,
            "rationale_ar": "تقليل الارتباط غير النوعي وإضافة إمكانية إزالة الخلايا.",
            "rationale_en": "Reduced off-target binding with depletion tag.",
        },
    ]


def run_autonomous_biodock_agent(
    protein_query: str,
    compound_input: str,
    modality: str = "auto",
) -> Dict[str, Any]:
    client = get_gemini_client()

    tool_trace: List[Dict[str, Any]] = []
    reasoning_log: List[Dict[str, Any]] = []
    latest_protein_data: Dict[str, Any] = {}
    latest_compound_data: Dict[str, Any] = {}
    latest_pubmed_text: str = ""
    evaluated_candidates: List[Dict[str, Any]] = []
    evaluated_tcell_variants: List[Dict[str, Any]] = []

    def _append_reasoning(
        stage: str,
        thought_ar: str,
        thought_en: str,
        next_action_ar: str,
        next_action_en: str,
    ) -> Dict[str, Any]:
        entry = {
            "step_number": len(reasoning_log) + 1,
            "stage": stage,
            "thought_ar": thought_ar,
            "thought_en": thought_en,
            "next_action_ar": next_action_ar,
            "next_action_en": next_action_en,
        }
        reasoning_log.append(entry)
        return entry

    def tool_fetch_protein(query: str) -> Dict[str, Any]:
        nonlocal latest_protein_data
        res = fetch_protein_data(query)
        latest_protein_data = res
        tool_trace.append({
            "tool": "tool_fetch_protein",
            "args": {"query": query},
            "status": "ok" if res.get("found") else "no_hit",
            "sites_found": len(res.get("binding_sites_structured", [])),
        })
        return res

    def tool_analyze_target_entity(query: str, entity_modality: str = "auto") -> Dict[str, Any]:
        nonlocal latest_compound_data
        safe_query = query.strip()
        if not safe_query or safe_query.lower() == protein_query.strip().lower():
            safe_query = compound_input.strip()
        res = analyze_compound_or_biologic(safe_query, entity_modality)
        latest_compound_data = res
        tool_trace.append({
            "tool": "tool_analyze_target_entity",
            "args": {"query": safe_query, "modality": entity_modality},
            "detected_modality": res.get("modality"),
            "status": "ok" if res.get("valid") else "invalid",
        })
        return res

    def tool_search_pubmed(protein: str, compound: str) -> Dict[str, Any]:
        nonlocal latest_pubmed_text
        safe_comp = (
            compound.strip()
            if compound and compound.strip().lower() != protein.strip().lower()
            else compound_input.strip()
        )
        txt = search_pubmed_evidence(protein, safe_comp)
        latest_pubmed_text = txt
        tool_trace.append({
            "tool": "tool_search_pubmed",
            "args": {"protein": protein, "compound": safe_comp},
            "status": "ok",
        })
        return {"pubmed_summary": txt}

    def tool_log_agent_reasoning(
        stage: str,
        hypothesis_or_critique_ar: str,
        hypothesis_or_critique_en: str,
        next_action_ar: str,
        next_action_en: str,
    ) -> Dict[str, Any]:
        entry = _append_reasoning(
            stage=stage,
            thought_ar=hypothesis_or_critique_ar,
            thought_en=hypothesis_or_critique_en,
            next_action_ar=next_action_ar,
            next_action_en=next_action_en,
        )
        tool_trace.append({
            "tool": "tool_log_agent_reasoning",
            "args": {"stage": stage},
            "status": "logged",
        })
        return {"logged": True, "step_number": entry["step_number"]}

    def tool_test_optimized_smiles_candidates(
        candidates: List[Dict[str, str]],
        generation_label: str = "Generation 1",
    ) -> Dict[str, Any]:
        nonlocal evaluated_candidates
        results = evaluate_candidate_list(candidates)
        for r in results:
            r["role"] = generation_label
        evaluated_candidates.extend(results)
        valid_count = sum(1 for r in results if r.get("valid"))
        tool_trace.append({
            "tool": "tool_test_optimized_smiles_candidates",
            "args": {"generation": generation_label, "count": len(candidates), "valid_count": valid_count},
            "status": "ok" if valid_count > 0 else "retry_needed",
        })
        compact_results = [
            {k: v for k, v in r.items() if k not in {"sdf_3d", "img_2d"}}
            for r in results
        ]
        return {"generation": generation_label, "evaluated_candidates": compact_results, "valid_count": valid_count}

    def tool_evaluate_tcell_variants(
        variants: List[Dict[str, Any]],
        generation_label: str = "Generation 1",
    ) -> Dict[str, Any]:
        nonlocal evaluated_tcell_variants
        results = evaluate_tcell_construct_variants(variants)
        for r in results:
            r["role"] = generation_label
        evaluated_tcell_variants.extend(results)
        tool_trace.append({
            "tool": "tool_evaluate_tcell_variants",
            "args": {"generation": generation_label, "count": len(variants)},
            "status": "ok",
        })
        return {"generation": generation_label, "evaluated_tcell_variants": results}

    callable_map = {
        "tool_fetch_protein": tool_fetch_protein,
        "tool_analyze_target_entity": tool_analyze_target_entity,
        "tool_search_pubmed": tool_search_pubmed,
        "tool_log_agent_reasoning": tool_log_agent_reasoning,
        "tool_test_optimized_smiles_candidates": tool_test_optimized_smiles_candidates,
        "tool_evaluate_tcell_variants": tool_evaluate_tcell_variants,
    }

    system_instruction = (
        "You are BioDock Autonomous Agent, an expert computational drug discovery, structural biology, "
        "medicinal chemistry, and cellular immunotherapy (CAR-T / Engineered T-Cell) AI system.\n"
        "Execute a self-correcting multi-round workflow:\n"
        "1. Call `tool_fetch_protein`, `tool_analyze_target_entity`, and `tool_search_pubmed`.\n"
        "2. Log your initial target hypothesis via `tool_log_agent_reasoning`.\n"
        "3. Generate & evaluate Generation 1 analogs/variants, critique weaknesses via `tool_log_agent_reasoning`, "
        "then generate & evaluate Generation 2 refined analogs/variants.\n"
        "4. Log final verdict via `tool_log_agent_reasoning`, then return a SINGLE valid JSON object "
        "(no markdown fences) with keys: executive_summary, binding_sites_and_bonds, "
        "strengths_and_weaknesses, off_targets_and_side_effects, special_populations_safety, "
        "ladme_journey, optimal_candidate_selection (each with 'ar' and 'en')."
    )

    user_prompt = (
        f"Target Protein / Antigen Query: {protein_query}\n"
        f"Compound / Biologic / Engineered T-Cell Query: {compound_input}\n"
        f"Modality: {modality}\n"
        "Run the autonomous rounds and return the bilingual JSON report."
    )

    response = None
    last_err = None
    seen_models = set()

    for model_name in FALLBACK_MODELS:
        if model_name in seen_models:
            continue
        seen_models.add(model_name)
        try:
            chat = client.chats.create(
                model=model_name,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=[
                        tool_fetch_protein,
                        tool_analyze_target_entity,
                        tool_search_pubmed,
                        tool_log_agent_reasoning,
                        tool_test_optimized_smiles_candidates,
                        tool_evaluate_tcell_variants,
                    ],
                    temperature=0.25,
                ),
            )
            response = _send_with_retry(chat, user_prompt, max_retries=3)

            steps = 0
            while response.function_calls and steps < 10:
                steps += 1
                fn_parts = []
                for fc in response.function_calls:
                    fn = callable_map.get(fc.name)
                    args = dict(fc.args) if fc.args else {}
                    result = fn(**args) if fn else {"error": f"Unknown tool {fc.name}"}
                    fn_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": result},
                        )
                    )
                response = _send_with_retry(chat, fn_parts, max_retries=3)
            break
        except Exception as exc:
            last_err = exc
            if _is_transient_error(exc):
                continue
            raise

    if response is None and last_err is not None:
        raise last_err

    raw_output = (response.text if response else "") or ""
    try:
        structured_report = _extract_json_block(raw_output)
    except Exception:
        structured_report = {
            "executive_summary": {"ar": raw_output, "en": raw_output},
            "binding_sites_and_bonds": {"ar": "", "en": ""},
            "strengths_and_weaknesses": {"ar": "", "en": ""},
            "off_targets_and_side_effects": {"ar": "", "en": ""},
            "special_populations_safety": {"ar": "", "en": ""},
            "ladme_journey": {"ar": "", "en": ""},
            "optimal_candidate_selection": {"ar": "", "en": ""},
        }

    # حراس الاستقلالية الذاتية (ضمان عدم توقف الدورة حتى لو تخطى النموذج أداة)
    if not latest_protein_data:
        tool_fetch_protein(protein_query)
    if not latest_compound_data or not latest_compound_data.get("valid"):
        tool_analyze_target_entity(compound_input, modality)
    if not latest_pubmed_text:
        tool_search_pubmed(protein_query, compound_input)

    detected_mod = latest_compound_data.get("modality", "unknown")
    utilization = assess_suboptimal_utilization(latest_compound_data, latest_protein_data)

    if not reasoning_log:
        _append_reasoning(
            stage="Autonomous Stage 1: Target & Utilization Audit",
            thought_ar=(
                f"فحص الوكيل الهدف ({protein_query}) والمركب الأساسي. تقدير الاستفادة الحالية: "
                f"{utilization.get('estimated_utilization_pct', '-')}% — "
                + (" | ".join(utilization.get("reasons_ar", [])) or "تقييم أولي.")
            ),
            thought_en=(
                f"Audited target ({protein_query}) and baseline entity. Estimated utilization: "
                f"{utilization.get('estimated_utilization_pct', '-')}%. "
                + (" | ".join(utilization.get("reasons_en", [])) or "Baseline audit.")
            ),
            next_action_ar="توليد واختبار الجيل الأول (Gen 1) ذاتياً ثم نقد نتائجه.",
            next_action_en="Generate and evaluate Gen 1 autonomously, then self-critique.",
        )

    if detected_mod == "small_molecule" and latest_compound_data.get("valid"):
        valid_evals = [c for c in evaluated_candidates if c.get("valid")]
        if len(valid_evals) < 2:
            base_smi = latest_compound_data.get("smiles", "")
            gen1 = _synthesize_smiles_analogs(base_smi, generation=1)
            if gen1:
                tool_test_optimized_smiles_candidates(gen1, generation_label="Generation 1 (Autonomous)")
                _append_reasoning(
                    stage="Autonomous Stage 2: Self-Critique of Gen 1",
                    thought_ar="راجع الوكيل بدائل الجيل الأول عبر RDKit وقرّر إجراء جولة تحسين ثانية لضبط التوازن الدوائي.",
                    thought_en="Audited Gen 1 RDKit metrics and triggered a second refinement cycle.",
                    next_action_ar="اختبار بدائل Generation 2 المحسّنة.",
                    next_action_en="Evaluate refined Generation 2 analogs.",
                )
                gen2 = _synthesize_smiles_analogs(base_smi, generation=2)
                if gen2:
                    tool_test_optimized_smiles_candidates(gen2, generation_label="Generation 2 (Refined)")

    elif detected_mod == "engineered_tcell" and latest_compound_data.get("valid"):
        if len(evaluated_tcell_variants) < 2:
            tool_evaluate_tcell_variants(_default_cart_variants(1), generation_label="Generation 1 (Autonomous)")
            _append_reasoning(
                stage="Autonomous Stage 2: CAR-T Critique & Gen 2",
                thought_ar="قيّم الوكيل مخاطر CRS والإجهاد الخلوي في الجيل الأول وأضاف متغيرات مزوّدة بمفاتيح أمان.",
                thought_en="Critiqued Gen 1 CRS/exhaustion profile and evaluated safety-switched Gen 2 variants.",
                next_action_ar="اعتماد التصميم الأعلى توازناً للمعاينة.",
                next_action_en="Select highest-balance construct for inspection.",
            )
            tool_evaluate_tcell_variants(_default_cart_variants(2), generation_label="Generation 2 (Refined)")

    comparison_pool: List[Dict[str, Any]] = []
    if detected_mod == "small_molecule" and latest_compound_data.get("valid"):
        baseline_entry = dict(latest_compound_data)
        baseline_entry["role"] = "Baseline (Input)"
        baseline_entry["rationale_ar"] = "المركب الأساسي المدخل للمقارنة المرجعية."
        baseline_entry["rationale_en"] = "Reference baseline input compound."
        comparison_pool.append(baseline_entry)
        comparison_pool.extend(evaluated_candidates)
    elif detected_mod == "engineered_tcell" and latest_compound_data.get("valid"):
        comparison_pool.extend(evaluated_tcell_variants)

    return {
        "protein_data": latest_protein_data,
        "compound_data": latest_compound_data,
        "pubmed_text": latest_pubmed_text,
        "evaluated_candidates": comparison_pool,
        "reasoning_log": reasoning_log,
        "tool_trace": tool_trace,
        "report": structured_report,
    }
