import io
import math
import re
import base64
import requests
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, FilterCatalog, Draw, AllChem

AA_WEIGHTS = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "E": 147.13, "Q": 146.15, "G": 75.07,  "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
HYDROPHOBIC_AAS = set("AVILMFYW")
POLAR_UNCHARGED_AAS = set("STNQCY")
POS_AAS = set("KRH")
NEG_AAS = set("DE")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

ELEMENT_COLORS = {
    "H": "#FFFFFF",
    "C": "#90A4AE",
    "O": "#FF3B30",
    "N": "#2979FF",
    "S": "#FFD600",
    "P": "#FF9100",
    "F": "#00E676",
    "CL": "#00C853",
    "BR": "#8D4E2A",
    "I": "#6A1B9A",
}

INTERACTION_BOND_COLORS = {
    "hydrogen_bond": "#00E5FF",      # سماوي - رابطة هيدروجينية
    "hydrophobic": "#D500F9",        # بنفسجي - تفاعل كاره للماء
    "electrostatic": "#FF4081",      # وردي - تفاعل إلكتروستاتيكي/أنيوني
    "metal_coordination": "#FFC400", # ذهبي - تنسيق معدني
}

REACTIVE_SITE_COLORS = {
    "h_bond": "#00E5FF",          # سماوي - قابلية رابطة هيدروجينية
    "covalent": "#FF9100",        # برتقالي - موقع محتمل لتفاعل تساهمي/كبريتي
    "hydrophobic": "#D500F9",     # بنفسجي - منطقة كارهة للماء/عطرية
    "electrostatic": "#FF4081",   # وردي - شحنة/تفاعل إلكتروستاتيكي
    "metal": "#FFC400",           # ذهبي - تنسيق معدني
}


def get_pains_alerts(mol) -> list:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog.FilterCatalog(params)
    entries = catalog.GetMatches(mol)
    return [entry.GetDescription() for entry in entries] if entries else ["None (Clean)"]


def generate_molecule_image_base64(smiles: str) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    img = Draw.MolToImage(mol, size=(420, 300))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_mol_3d_sdf(smiles: str) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    mol_h = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol_h, randomSeed=42)
    if status != 0:
        return ""
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass
    return Chem.MolToMolBlock(mol_h)


def _extract_residue_numbers(pos_str: str) -> list:
    nums = []
    for tok in re.findall(r"\d+", str(pos_str)):
        val = int(tok)
        if 1 <= val <= 5000:
            nums.append(val)
    return nums[:30]


def _classify_site_bond_types(text_blob: str, seq_slice: str = "") -> list:
    bonds = set()
    t = text_blob.lower()

    if any(k in t for k in ["hydrophobic", "heme", "lipid", "membrane", "arachidonate", "pocket", "aromatic", "phenyl"]):
        bonds.add("Hydrophobic / Van der Waals (تفاعلات كارهة للماء وفان دير فالس)")
    if any(k in t for k in ["hydrogen", "polar", "hydroxyl", "amide", "sulfonamide", "carbonyl", "serine", "tyrosine"]):
        bonds.add("Hydrogen Bonding (روابط هيدروجينية)")
    if any(k in t for k in ["electrostatic", "salt", "charged", "arginine", "lysine", "aspartate", "glutamate", "carboxylate"]):
        bonds.add("Ionic / Electrostatic / Salt Bridge (تفاعلات أيونية وإلكتروستاتيكية)")
    if any(k in t for k in ["metal", "zinc", "iron", "magnesium", "calcium", "copper", "chelat", "atp", "mg2+", "zn2+"]):
        bonds.add("Metal Coordination / Chelation (تنسيق أو ارتباط معدني)")
    if any(k in t for k in ["covalent", "disulfide", "thiol", "cysteine"]):
        bonds.add("Covalent / Disulfide Potential (إمكانية ارتباط تساهمي أو كبريتي)")
    if any(k in t for k in ["extracellular", "ig-like", "antigen", "epitope", "surface", "receptor"]):
        bonds.add("Protein-Protein Interface / Complementary Surface (تفاعل سطحي بروتيني متكامل)")

    if seq_slice:
        s = seq_slice.upper()
        if any(c in HYDROPHOBIC_AAS for c in s):
            bonds.add("Hydrophobic / Van der Waals (تفاعلات كارهة للماء وفان دير فالس)")
        if any(c in POLAR_UNCHARGED_AAS for c in s):
            bonds.add("Hydrogen Bonding (روابط هيدروجينية)")
        if any(c in POS_AAS or c in NEG_AAS for c in s):
            bonds.add("Ionic / Electrostatic / Salt Bridge (تفاعلات أيونية وإلكتروستاتيكية)")
        if "C" in s:
            bonds.add("Covalent / Disulfide Potential (إمكانية ارتباط تساهمي أو كبريتي)")

    if not bonds:
        bonds.update([
            "Hydrogen Bonding (روابط هيدروجينية)",
            "Hydrophobic / Van der Waals (تفاعلات كارهة للماء وفان دير فالس)",
        ])
    return sorted(bonds)


def parse_pdb_structure_sites(pdb_id: str, target_residues: list = None) -> dict:
    clean_id = (pdb_id or "").strip().upper()
    if not clean_id or clean_id == "NONE":
        return {"pdb_id": clean_id, "parsed": False, "residues_count": 0, "chains": [], "pocket_residues": []}

    url = f"https://files.rcsb.org/download/{clean_id}.pdb"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200 or not resp.text:
            return {"pdb_id": clean_id, "parsed": False, "residues_count": 0, "chains": [], "pocket_residues": []}
    except Exception:
        return {"pdb_id": clean_id, "parsed": False, "residues_count": 0, "chains": [], "pocket_residues": []}

    seen_res = {}
    chains = set()
    target_set = set(target_residues or [])

    for line in resp.text.splitlines():
        if not line.startswith("ATOM"):
            continue
        res_name3 = line[17:20].strip()
        chain_id = line[21:22].strip() or "A"
        res_seq_str = line[22:26].strip()
        if res_name3 not in THREE_TO_ONE or not res_seq_str.lstrip("-").isdigit():
            continue
        res_num = int(res_seq_str)
        aa1 = THREE_TO_ONE[res_name3]
        chains.add(chain_id)

        key = (chain_id, res_num)
        if key not in seen_res:
            if aa1 in HYDROPHOBIC_AAS:
                chem_class = "Hydrophobic (كاره للماء)"
            elif aa1 in POLAR_UNCHARGED_AAS:
                chem_class = "Polar Uncharged (قطبي متعادل)"
            elif aa1 in POS_AAS:
                chem_class = "Positively Charged (موجب الشحنة)"
            elif aa1 in NEG_AAS:
                chem_class = "Negatively Charged (سالب الشحنة)"
            else:
                chem_class = "Neutral"

            seen_res[key] = {
                "chain": chain_id,
                "res_num": res_num,
                "res3": res_name3,
                "aa1": aa1,
                "chem_class": chem_class,
                "in_annotated_site": (res_num in target_set) if target_set else False,
            }

    all_res = list(seen_res.values())
    focused = [r for r in all_res if r["in_annotated_site"]] if target_set else all_res[:24]

    return {
        "pdb_id": clean_id,
        "parsed": True,
        "residues_count": len(all_res),
        "chains": sorted(chains),
        "pocket_residues": focused[:35],
    }


def fetch_protein_data(protein_query: str) -> dict:
    url = (
        f"https://rest.uniprot.org/uniprotkb/search?"
        f"query={requests.utils.quote(protein_query)}+AND+reviewed:true&format=json&size=1"
    )
    response = requests.get(url, timeout=15)

    if response.status_code != 200 or not response.json().get("results"):
        return {
            "found": False,
            "query": protein_query,
            "raw_text": f"No reviewed UniProt entry found for: {protein_query}",
            "pdb_ids": [],
            "binding_sites_structured": [],
            "highlight_residues": [],
            "pdb_structure_analysis": {},
        }

    data = response.json()["results"][0]
    accession = data.get("primaryAccession", "N/A")
    protein_name = (
        data.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "N/A")
    )
    organism = data.get("organism", {}).get("scientificName", "N/A")
    seq_obj = data.get("sequence", {})
    sequence = seq_obj.get("value", "")
    seq_len = seq_obj.get("length", len(sequence) if sequence else "N/A")

    function_text = "Not available"
    for comment in data.get("comments", []):
        if comment.get("commentType") == "FUNCTION":
            function_text = comment.get("texts", [{}])[0].get("value", "")
            break

    pdb_ids = [
        ref["id"]
        for ref in data.get("uniProtKBCrossReferences", [])
        if ref.get("database") == "PDB"
    ][:6]

    structured_sites = []
    highlight_residues = []

    for feat in data.get("features", []):
        ftype = feat.get("type", "")
        if ftype in {"Active site", "Binding site", "Site", "Domain", "Region", "Mutagenesis", "Topological domain"}:
            loc = feat.get("location", {})
            start = loc.get("start", {}).get("value")
            end = loc.get("end", {}).get("value")
            desc = feat.get("description", "").strip()
            pos_str = f"{start}-{end}" if start and end and start != end else (f"{start}" if start else "Unspecified")

            seq_slice = ""
            site_res_nums = []
            if sequence and isinstance(start, int) and isinstance(end, int) and 1 <= start <= end <= len(sequence):
                seq_slice = sequence[start - 1 : min(end, start + 19)]
                site_res_nums = list(range(start, min(end, start + 10) + 1))
            else:
                site_res_nums = _extract_residue_numbers(pos_str)

            bond_types = _classify_site_bond_types(f"{ftype} {desc} {function_text}", seq_slice)

            if ftype in {"Active site", "Binding site", "Site"} or (
                ftype == "Topological domain" and "extracellular" in desc.lower()
            ):
                highlight_residues.extend(site_res_nums)

            structured_sites.append({
                "site_type": ftype,
                "position": pos_str,
                "description": desc or "Annotated functional/binding region",
                "residues_snippet": seq_slice if seq_slice else "N/A",
                "residue_numbers": site_res_nums[:12],
                "bond_types": bond_types,
            })

    if not structured_sites:
        structured_sites.append({
            "site_type": "Functional / Putative Interaction Region",
            "position": "See PDB / Function",
            "description": function_text[:220],
            "residues_snippet": sequence[:20] if sequence else "N/A",
            "residue_numbers": [],
            "bond_types": _classify_site_bond_types(function_text, sequence[:20] if sequence else ""),
        })

    highlight_residues = sorted(set(r for r in highlight_residues if 1 <= r <= 5000))[:45]
    structured_sites = structured_sites[:12]

    pdb_analysis = parse_pdb_structure_sites(pdb_ids[0], highlight_residues) if pdb_ids else {}

    sites_summary_lines = [
        f"- [{s['site_type']}] Pos {s['position']} | {s['description']} | Residues: {s['residues_snippet']} | Bonds: {', '.join(s['bond_types'])}"
        for s in structured_sites
    ]

    raw_text = (
        f"Protein Name: {protein_name}\n"
        f"UniProt ID: {accession}\n"
        f"Organism: {organism}\n"
        f"Sequence Length: {seq_len} aa\n"
        f"Top PDB Structures: {', '.join(pdb_ids) if pdb_ids else 'None'}\n"
        f"Highlighted Site Residues: {highlight_residues if highlight_residues else 'None'}\n"
        f"PDB Structural Residues Parsed: {pdb_analysis.get('residues_count', 0)}\n"
        f"Biological Function: {function_text}\n"
        f"Mapped Sites & Bond Types:\n" + "\n".join(sites_summary_lines)
    )

    return {
        "found": True,
        "query": protein_query,
        "accession": accession,
        "protein_name": protein_name,
        "organism": organism,
        "seq_len": seq_len,
        "function_text": function_text,
        "pdb_ids": pdb_ids,
        "binding_sites_structured": structured_sites,
        "highlight_residues": highlight_residues,
        "pdb_structure_analysis": pdb_analysis,
        "raw_text": raw_text,
    }


def _balance_score(mw: float, logp: float, tpsa: float, hbd: int, hba: int, qed: float, violations: int, pains: list) -> float:
    score = 50.0 + (qed * 30.0)
    score -= violations * 12.0
    if pains and pains != ["None (Clean)"]:
        score -= 15.0 * len(pains)
    if 180 <= mw <= 480:
        score += 8.0
    if 1.0 <= logp <= 3.5:
        score += 8.0
    elif logp > 4.5:
        score -= 8.0
    if 40.0 <= tpsa <= 115.0:
        score += 6.0
    if hbd <= 5 and hba <= 10:
        score += 4.0
    return round(max(0.0, min(100.0, score)), 1)


def compute_rdkit_metrics(name: str, smiles: str, formula: str = "N/A", role: str = "Candidate") -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "valid": False,
            "modality": "small_molecule",
            "role": role,
            "name": name,
            "smiles": smiles,
            "error": "Invalid SMILES",
        }

    canonical_smiles = Chem.MolToSmiles(mol)
    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    tpsa = round(Descriptors.TPSA(mol), 2)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    aromatic_rings = Lipinski.NumAromaticRings(mol)
    qed_score = round(QED.qed(mol), 3)
    pains = get_pains_alerts(mol)

    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    opt_score = _balance_score(mw, logp, tpsa, hbd, hba, qed_score, violations, pains)

    barrier_crossing = (
        "High permeability / barrier crossing potential (عبور مرتفع محتمل للحواجز)"
        if (mw < 450 and 1.2 <= logp <= 4.5 and tpsa < 90)
        else "Limited / selective barrier crossing (عبور محدود أو انتقائي للحواجز)"
    )
    solubility_profile = (
        "Low aqueous solubility risk (مخاطر ذائبية مائية منخفضة)"
        if logp > 3.5
        else "Balanced aqueous/lipophilic balance (توازن جيد بين الذائبية والمحبة للدهون)"
    )

    return {
        "valid": True,
        "modality": "small_molecule",
        "role": role,
        "name": name,
        "smiles": canonical_smiles,
        "formula": formula,
        "mw": mw,
        "logp": logp,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "rot_bonds": rot_bonds,
        "aromatic_rings": aromatic_rings,
        "qed": qed_score,
        "lipinski_violations": violations,
        "pains": pains,
        "optimization_score": opt_score,
        "barrier_crossing": barrier_crossing,
        "solubility_profile": solubility_profile,
        "sdf_3d": generate_mol_3d_sdf(canonical_smiles),
        "img_2d": generate_molecule_image_base64(canonical_smiles),
    }


def analyze_biologic_sequence(name: str, sequence_input: str) -> dict:
    cleaned = "".join(ch for ch in sequence_input.upper() if ch.isalpha())
    valid_aas = [aa for aa in cleaned if aa in AA_WEIGHTS]
    if not valid_aas:
        return {
            "valid": False,
            "modality": "biologic_peptide",
            "name": name,
            "sequence": sequence_input,
            "error": "No valid standard amino acid sequence detected.",
        }

    seq = "".join(valid_aas)
    length = len(seq)
    approx_mw_da = round(sum(AA_WEIGHTS[aa] for aa in seq) - max(0, length - 1) * 18.02, 2)
    approx_mw_kda = round(approx_mw_da / 1000.0, 3)

    hydrophobic_pct = round(100.0 * sum(1 for aa in seq if aa in HYDROPHOBIC_AAS) / length, 1)
    polar_pct = round(100.0 * sum(1 for aa in seq if aa in POLAR_UNCHARGED_AAS) / length, 1)
    pos_count = sum(1 for aa in seq if aa in POS_AAS)
    neg_count = sum(1 for aa in seq if aa in NEG_AAS)
    net_charge_p74 = pos_count - neg_count

    return {
        "valid": True,
        "modality": "biologic_peptide",
        "name": name,
        "sequence": seq,
        "length_aa": length,
        "approx_mw_da": approx_mw_da,
        "approx_mw_kda": approx_mw_kda,
        "hydrophobic_pct": hydrophobic_pct,
        "polar_pct": polar_pct,
        "net_charge_ph74": net_charge_p74,
        "pos_residues": pos_count,
        "neg_residues": neg_count,
        "barrier_crossing": "Low passive membrane/placental diffusion; proteolytic sensitivity (انتشار سلبي منخفض عبر الأغشية وحساسية للتحلل الإنزيمي)",
        "solubility_profile": "Biologic/peptide profile — depends on charge balance, folding, and formulation (يعتمد على الشحنة والطي والصياغة الدوائية)",
    }


def analyze_engineered_tcell_construct(construct_input: str) -> dict:
    text = construct_input.strip()
    lower_t = text.lower()

    if "tcr" in lower_t and "car" not in lower_t:
        receptor_type = "Engineered TCR (مستقبل خلية تائية مهندس يعتمد على MHC)"
    else:
        receptor_type = "Chimeric Antigen Receptor — CAR-T (مستقبل مستضد خيمري مستقل عن MHC)"

    costim = []
    if "4-1bb" in lower_t or "41bb" in lower_t or "cd137" in lower_t:
        costim.append("4-1BB (CD137) — استمرارية أطول ونمط استقلابي تأكسدي")
    if "cd28" in lower_t:
        costim.append("CD28 — تنشيط سريع واستجابة حادة عالية")
    if "ox40" in lower_t or "icos" in lower_t:
        costim.append("OX40 / ICOS — تنشيط مشترك إضافي (الجيل الثالث)")
    if not costim:
        costim.append("CD28 / 4-1BB (نطاق تنشيط مشترك قياسي للجيل الثاني)")

    if len(costim) >= 2:
        generation = "3rd Generation CAR (الجيل الثالث — نطاقان للتنشيط المشترك)"
    else:
        generation = "2nd Generation CAR (الجيل الثاني — نطاق تنشيط مشترك + CD3ζ)"

    hinge_tm = "CD8α / CD28 Hinge & Transmembrane Domain (منطقة مفصلية وغشائية)"
    if "igg" in lower_t:
        hinge_tm = "IgG-derived Hinge & Transmembrane Domain (منطقة مفصلية مشتقة من IgG)"

    return {
        "valid": True,
        "modality": "engineered_tcell",
        "role": "Baseline Engineered T-Cell Construct",
        "name": text,
        "receptor_type": receptor_type,
        "generation": generation,
        "extracellular_domain": "scFv / Antigen-Recognition Domain (نطاق تعرف خارجي على المستضد السطحي)",
        "hinge_transmembrane": hinge_tm,
        "costimulatory_domains": costim,
        "signaling_domain": "CD3ζ ITAM Signaling Domain (نطاق الإشارة الخلوية الداخلي)",
        "delivery_and_trafficking": "Autologous / Allogeneic Ex-Vivo Engineered Living Cells — IV Infusion & Active Homing (خلايا حية مهندسة تتكاثر وتنتقل نشطاً عبر الدورة الدموية)",
        "mhc_dependency": "MHC-Independent Surface Recognition (تعرف مباشر على المستضد السطحي دون الحاجة لعرض MHC)" if "CAR" in receptor_type else "MHC-Restricted Recognition (مقيد بعرض MHC)",
        "key_clinical_risks": "Cytokine Release Syndrome (CRS), ICANS Neurotoxicity, On-Target/Off-Tumor Toxicity, B-Cell Aplasia (بحسب المستضد)",
    }


def analyze_compound_or_biologic(query_input: str, modality: str = "auto") -> dict:
    q = query_input.strip()
    lower_q = q.lower()
    upper_q = "".join(ch for ch in q.upper() if ch.isalpha())

    is_tcell = modality == "engineered_tcell" or (
        modality == "auto"
        and any(k in lower_q for k in ["car-t", "cart", "car t", "t-cell", "t cell", "scfv", "cd3z", "4-1bb", "cd28"])
    )
    if is_tcell:
        return analyze_engineered_tcell_construct(q)

    is_biologic = modality == "biologic_peptide" or (
        modality == "auto"
        and len(upper_q) >= 4
        and all(ch in AA_WEIGHTS for ch in upper_q)
        and Chem.MolFromSmiles(q) is None
    )

    if is_biologic:
        return analyze_biologic_sequence(q, q)

    smiles = None
    formula = "N/A"
    pubchem_url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(q)}/property/CanonicalSMILES,ConnectivitySMILES,MolecularFormula/JSON"
    )
    try:
        res = requests.get(pubchem_url, timeout=15)
        if res.status_code == 200:
            props = res.json().get("PropertyTable", {}).get("Properties", [{}])[0]
            smiles = props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
            formula = props.get("MolecularFormula", "N/A")
    except Exception:
        pass

    if not smiles:
        smiles = q

    return compute_rdkit_metrics(q, smiles, formula, role="Baseline")


def evaluate_candidate_list(candidates: list) -> list:
    evaluated = []
    for item in candidates:
        name = item.get("name", "Candidate")
        smiles = item.get("smiles", "").strip()
        metrics = compute_rdkit_metrics(name, smiles, role="Optimized Analog")
        metrics["rationale_ar"] = item.get("rationale_ar", "")
        metrics["rationale_en"] = item.get("rationale_en", "")
        evaluated.append(metrics)
    return evaluated


def evaluate_tcell_construct_variants(variants: list) -> list:
    evaluated = []
    for item in variants:
        evaluated.append({
            "valid": True,
            "modality": "engineered_tcell",
            "role": "Engineered CAR Variant",
            "name": item.get("name", "CAR Variant"),
            "scfv_affinity": item.get("scfv_affinity", "Tuned scFv"),
            "hinge_tm": item.get("hinge_tm", "CD8α Hinge/TM"),
            "costimulatory": item.get("costimulatory", "4-1BB + CD3ζ"),
            "safety_switch": item.get("safety_switch", "iCasp9 / EGFRt"),
            "balance_score": item.get("balance_score", 82.0),
            "rationale_ar": item.get("rationale_ar", ""),
            "rationale_en": item.get("rationale_en", ""),
        })
    return evaluated


def search_pubmed_evidence(protein: str, compound: str) -> str:
    query = f"({protein}) AND ({compound})"
    search_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        f"db=pubmed&term={requests.utils.quote(query)}&retmode=json&retmax=5"
    )
    try:
        res = requests.get(search_url, timeout=15)
        if res.status_code != 200:
            return "PubMed connection error."

        id_list = res.json().get("esearchresult", {}).get("idlist", [])
        count = res.json().get("esearchresult", {}).get("count", "0")

        if not id_list:
            return f"PubMed total articles for ({protein} + {compound}): 0"

        summary_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
            f"db=pubmed&id={','.join(id_list)}&retmode=json"
        )
        sum_res = requests.get(summary_url, timeout=15).json().get("result", {})
        titles = [f"- [PMID: {pmid}] {sum_res[pmid]['title']}" for pmid in id_list if pmid in sum_res]
        return f"Total PubMed articles: {count}\nTop recent papers:\n" + "\n".join(titles)
    except Exception as e:
        return f"PubMed lookup note: {e}"


def assess_suboptimal_utilization(compound_data: dict, protein_data: dict) -> dict:
    reasons_ar = []
    reasons_en = []
    penalty = 0

    if compound_data.get("modality") == "small_molecule" and compound_data.get("valid"):
        logp = compound_data.get("logp", 0.0)
        tpsa = compound_data.get("tpsa", 0.0)
        qed_val = compound_data.get("qed", 0.0)
        violations = compound_data.get("lipinski_violations", 0)
        pains = compound_data.get("pains", [])

        if logp > 3.5:
            penalty += 25
            reasons_ar.append(f"ارتفاع المحبة للدهون (LogP={logp}) قد يرفع الارتباط غير النوعي ويقلل الذائبية.")
            reasons_en.append(f"Elevated lipophilicity (LogP={logp}) may increase non-specific binding and limit solubility.")
        if tpsa < 60 or tpsa > 120:
            penalty += 15
            reasons_ar.append(f"القطبية السطحية (TPSA={tpsa}) خارج النطاق المتوازن للموقع.")
            reasons_en.append(f"Polarity (TPSA={tpsa}) sits outside a balanced pocket-fitting window.")
        if qed_val < 0.65:
            penalty += 20
            reasons_ar.append(f"مؤشر التشابه الدوائي (QED={qed_val}) دون المستوى الأمثل.")
            reasons_en.append(f"Drug-likeness (QED={qed_val}) is below optimal balance.")
        if violations > 0:
            penalty += 20
            reasons_ar.append(f"وجود {violations} مخالفة لمعايير Lipinski.")
            reasons_en.append(f"{violations} Lipinski rule violation(s) detected.")
        if pains and pains != ["None (Clean)"]:
            penalty += 25
            reasons_ar.append("ظهور تنبيهات PAINS قد تسبب تداخلات غير مرغوبة.")
            reasons_en.append("PAINS alerts indicate potential promiscuous interactions.")

    sites = protein_data.get("binding_sites_structured", [])
    if not sites:
        penalty += 10
        reasons_ar.append("محدودية توصيف مواقع الارتباط التفصيلية للهدف.")
        reasons_en.append("Limited annotated binding-site resolution for the target.")

    suboptimal = penalty >= 20 or not reasons_ar
    if not reasons_ar:
        reasons_ar.append("يمكن تحسين التكمّل الفراغي والروابط القطبية داخل الجيب لرفع كفاءة الارتباط.")
        reasons_en.append("Spatial complementarity and polar contact density can still be improved.")

    estimated_utilization = max(25, min(88, 95 - penalty))
    return {
        "is_suboptimal": suboptimal,
        "estimated_utilization_pct": estimated_utilization,
        "reasons_ar": reasons_ar,
        "reasons_en": reasons_en,
    }


def analyze_ligand_reactive_heads(sdf_block: str, smiles: str = "") -> list:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None and sdf_block:
        mol = Chem.MolFromMolBlock(sdf_block, sanitize=False)
    if mol is None:
        return []

    mol_h = Chem.AddHs(mol)
    conf = mol_h.GetConformer() if mol_h.GetNumConformers() > 0 else None
    sites = []

    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol().upper()
        idx = atom.GetIdx()
        pos = [0.0, 0.0, 0.0]
        if conf is not None:
            p = conf.GetAtomPosition(idx)
            pos = [round(float(p.x), 2), round(float(p.y), 2), round(float(p.z), 2)]

        tags = []
        if sym in {"O", "N"}:
            tags.append(("h_bond", f"{sym}{idx+1}: H-Bond Site", REACTIVE_SITE_COLORS["h_bond"]))
            if atom.GetFormalCharge() != 0:
                tags.append(("electrostatic", f"{sym}{idx+1}: Ionic/Charge", REACTIVE_SITE_COLORS["electrostatic"]))
        elif sym == "S":
            tags.append(("covalent", f"S{idx+1}: Covalent/Thiol Potential", REACTIVE_SITE_COLORS["covalent"]))
            tags.append(("metal", f"S{idx+1}: Metal Chelation", REACTIVE_SITE_COLORS["metal"]))
        elif sym in {"F", "CL", "BR", "I"}:
            tags.append(("covalent", f"{sym}{idx+1}: Halogen/Covalent Handle", REACTIVE_SITE_COLORS["covalent"]))
        elif sym == "C" and atom.GetIsAromatic():
            tags.append(("hydrophobic", f"C{idx+1}: Aromatic/π-Stack", REACTIVE_SITE_COLORS["hydrophobic"]))

        for kind, label, color in tags:
            sites.append({
                "atom_idx": idx,
                "element": sym,
                "kind": kind,
                "label": label,
                "color": color,
                "coord": pos,
            })
            if len(sites) >= 14:
                break
        if len(sites) >= 14:
            break

    if not sites:
        sites.append({
            "atom_idx": 0,
            "element": "C",
            "kind": "hydrophobic",
            "label": "Core Scaffold: Hydrophobic",
            "color": REACTIVE_SITE_COLORS["hydrophobic"],
            "coord": [0.0, 0.0, 0.0],
        })
    return sites


def scan_whole_enzyme_potential_sites(pdb_id: str, pocket_residues: list = None) -> dict:
    clean_id = (pdb_id or "").strip().upper()
    if not clean_id or clean_id == "NONE":
        return {"pocket_atoms": [], "whole_enzyme_sites": [], "interacting_atoms": []}

    url = f"https://files.rcsb.org/download/{clean_id}.pdb"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200 or not resp.text:
            return {"pocket_atoms": [], "whole_enzyme_sites": [], "interacting_atoms": []}
    except Exception:
        return {"pocket_atoms": [], "whole_enzyme_sites": [], "interacting_atoms": []}

    pocket_set = set(pocket_residues or [])
    pocket_atoms = []
    interacting_atoms = []
    whole_enzyme_sites = []
    seen_whole = set()

    for line in resp.text.splitlines():
        if not line.startswith("ATOM"):
            continue
        res_name = line[17:20].strip()
        if res_name not in THREE_TO_ONE:
            continue
        chain = line[21:22].strip() or "A"
        res_seq = line[22:26].strip()
        if not res_seq.lstrip("-").isdigit():
            continue
        res_num = int(res_seq)
        atom_name = line[12:16].strip()
        elem = (line[76:78].strip() or atom_name[0]).upper()
        try:
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError:
            continue

        atom_rec = {
            "chain": chain,
            "res_num": res_num,
            "res_name": res_name,
            "atom_name": atom_name,
            "element": elem,
            "x": round(x, 2),
            "y": round(y, 2),
            "z": round(z, 2),
        }

        if pocket_set and res_num in pocket_set:
            pocket_atoms.append(atom_rec)
            if atom_name in {"OG", "OG1", "OH", "NZ", "NE", "NH1", "NH2", "OD1", "OD2", "OE1", "OE2", "SG", "ND1", "NE2"}:
                interacting_atoms.append(atom_rec)

        key = (chain, res_num // 25)
        if key not in seen_whole and res_name in {"CYS", "HIS", "ASP", "GLU", "LYS", "ARG", "SER", "TYR", "TRP", "PHE"}:
            seen_whole.add(key)
            if res_name == "CYS":
                kind, bond_ar = "covalent", "تساهمي/كبريتي محتمل"
            elif res_name in {"ASP", "GLU", "LYS", "ARG"}:
                kind, bond_ar = "electrostatic", "إلكتروستاتيكي/ملحي محتمل"
            elif res_name in {"SER", "TYR"}:
                kind, bond_ar = "h_bond", "هيدروجيني محتمل"
            elif res_name == "HIS":
                kind, bond_ar = "metal", "تنسيق معدني/هستيدين محتمل"
            else:
                kind, bond_ar = "hydrophobic", "كاره للماء/عطري محتمل"

            whole_enzyme_sites.append({
                "chain": chain,
                "res_num": res_num,
                "res_name": res_name,
                "kind": kind,
                "bond_ar": bond_ar,
                "color": REACTIVE_SITE_COLORS[kind],
                "coord": [atom_rec["x"], atom_rec["y"], atom_rec["z"]],
            })
            if len(whole_enzyme_sites) >= 28:
                break

    return {
        "pocket_atoms": pocket_atoms[:140],
        "interacting_atoms": interacting_atoms[:18],
        "whole_enzyme_sites": whole_enzyme_sites,
    }


def compute_relative_scale_metrics(compound_data: dict, pocket_atoms: list, highlight_residues: list) -> dict:
    if pocket_atoms:
        xs = [a["x"] for a in pocket_atoms]
        ys = [a["y"] for a in pocket_atoms]
        zs = [a["z"] for a in pocket_atoms]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)
        pocket_span_a = round(math.sqrt(dx**2 + dy**2 + dz**2), 2)
        pocket_box_vol_a3 = round(max(dx, 1.0) * max(dy, 1.0) * max(dz, 1.0), 1)
        cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
    else:
        dx = dy = dz = 14.0
        pocket_span_a = 24.2
        pocket_box_vol_a3 = 2744.0
        cx, cy, cz = 0.0, 0.0, 0.0

    mw = float(compound_data.get("mw") or 0.0)
    heavy_atoms = max(1, int(round(mw / 13.5))) if mw > 0 else 12
    est_ligand_radius_a = round(max(2.2, min(8.5, 1.1 * (heavy_atoms ** (1.0 / 3.0)))), 2)
    est_ligand_vol_a3 = round((4.0 / 3.0) * math.pi * (est_ligand_radius_a ** 3), 1)
    occupancy_pct = round(min(99.0, max(5.0, (est_ligand_vol_a3 / max(pocket_box_vol_a3, 1.0)) * 100.0)), 1)

    if occupancy_pct < 25:
        fit_status = "Loose / Partial Pocket Occupancy (إشغال جزئي للجيب)"
    elif occupancy_pct <= 82:
        fit_status = "Balanced / Complementary Fit (توافق فراغي متوازن)"
    else:
        fit_status = "Steric Crowding Risk (احتمال تزاحم فراغي)"

    return {
        "pocket_residues_count": len(highlight_residues or []),
        "pocket_span_a": pocket_span_a,
        "pocket_box_vol_a3": pocket_box_vol_a3,
        "pocket_center": [round(cx, 2), round(cy, 2), round(cz, 2)],
        "ligand_heavy_atoms": heavy_atoms,
        "est_ligand_radius_a": est_ligand_radius_a,
        "est_ligand_vol_a3": est_ligand_vol_a3,
        "pocket_occupancy_pct": occupancy_pct,
        "fit_status": fit_status,
    }


def build_complex_3d_payload(
    pdb_id: str,
    sdf_block: str,
    highlight_residues: list,
    bond_types: list,
    compound_data: dict = None,
) -> dict:
    compound_data = compound_data or {}
    smiles = compound_data.get("smiles", "")
    scan = scan_whole_enzyme_potential_sites(pdb_id, highlight_residues)
    pocket_atoms = scan["pocket_atoms"]
    interacting_atoms = scan["interacting_atoms"]
    whole_sites = scan["whole_enzyme_sites"]

    scale = compute_relative_scale_metrics(compound_data, pocket_atoms, highlight_residues)
    cx, cy, cz = scale["pocket_center"]

    if pocket_atoms:
        xs = [a["x"] for a in pocket_atoms]
        ys = [a["y"] for a in pocket_atoms]
        zs = [a["z"] for a in pocket_atoms]
        pocket_box = {
            "min": [round(min(xs) - 1.5, 2), round(min(ys) - 1.5, 2), round(min(zs) - 1.5, 2)],
            "max": [round(max(xs) + 1.5, 2), round(max(ys) + 1.5, 2), round(max(zs) + 1.5, 2)],
            "center": [cx, cy, cz],
        }
    else:
        pocket_box = {
            "min": [-8.0, -8.0, -8.0],
            "max": [8.0, 8.0, 8.0],
            "center": [0.0, 0.0, 0.0],
        }

    reactive_heads = analyze_ligand_reactive_heads(sdf_block, smiles)

    joined_bonds = " ".join(bond_types or []).lower()
    active_types = []
    if "hydrogen" in joined_bonds:
        active_types.append("hydrogen_bond")
    if "hydrophobic" in joined_bonds or "van der waals" in joined_bonds:
        active_types.append("hydrophobic")
    if "ionic" in joined_bonds or "electrostatic" in joined_bonds:
        active_types.append("electrostatic")
    if "metal" in joined_bonds:
        active_types.append("metal_coordination")
    if not active_types:
        active_types = ["hydrogen_bond", "hydrophobic"]

    interactions = []
    atom_bonds = []

    for idx, atom in enumerate(interacting_atoms[:10]):
        btype = active_types[idx % len(active_types)]
        color = INTERACTION_BOND_COLORS.get(btype, "#00E5FF")
        p_coord = [atom["x"], atom["y"], atom["z"]]
        interactions.append({
            "type": btype,
            "color": color,
            "start": [cx, cy, cz],
            "end": p_coord,
            "residue": f"{atom['res_name']}{atom['res_num']} ({atom['chain']})",
            "atom_name": atom["atom_name"],
        })
        head = reactive_heads[idx % len(reactive_heads)] if reactive_heads else {"label": "Core", "element": "C"}
        atom_bonds.append({
            "type": btype,
            "bond_label_ar": {
                "hydrogen_bond": "رابطة هيدروجينية",
                "hydrophobic": "تفاعل كاره للماء",
                "electrostatic": "تفاعل إلكتروستاتيكي/ملحي",
                "metal_coordination": "تنسيق معدني",
            }.get(btype, btype),
            "color": color,
            "ligand_head": head["label"],
            "pocket_residue": f"{atom['res_name']}{atom['res_num']} ({atom['chain']})",
            "pocket_atom": atom["atom_name"],
            "pocket_coord": p_coord,
        })

    labeled_residues = []
    seen_res = set()
    for a in interacting_atoms:
        key = (a["chain"], a["res_num"])
        if key not in seen_res:
            seen_res.add(key)
            labeled_residues.append({
                "chain": a["chain"],
                "res_num": a["res_num"],
                "label": f"{a['res_name']}{a['res_num']} ({a['atom_name']})",
            })

    return {
        "pdb_id": (pdb_id or "").upper(),
        "sdf_block": sdf_block or "",
        "highlight_residues": highlight_residues or [],
        "labeled_residues": labeled_residues[:8],
        "pocket_box": pocket_box,
        "interactions": interactions,
        "atom_bonds": atom_bonds,
        "reactive_heads": reactive_heads,
        "whole_enzyme_sites": whole_sites,
        "scale_metrics": scale,
        "element_colors": ELEMENT_COLORS,
        "bond_colors": INTERACTION_BOND_COLORS,
    }


ELEMENT_AND_GROUP_LIBRARY = {
    "C (Methyl -CH3)": {"atomic_num": 6, "smiles_frag": "C", "label_ar": "كربون / ميثيل (كاره للماء)"},
    "N (Amino -NH2)": {"atomic_num": 7, "smiles_frag": "N", "label_ar": "نيتروجين / أمين (رابطة هيدروجينية/ملحية)"},
    "O (Hydroxyl -OH)": {"atomic_num": 8, "smiles_frag": "O", "label_ar": "أكسجين / هيدروكسيل (رابطة هيدروجينية)"},
    "F (Fluoro -F)": {"atomic_num": 9, "smiles_frag": "F", "label_ar": "فلور (استقرار استقلابي وقطبية)"},
    "Cl (Chloro -Cl)": {"atomic_num": 17, "smiles_frag": "Cl", "label_ar": "كلور (كاره للماء/رابطة هالوجينية)"},
    "Br (Bromo -Br)": {"atomic_num": 35, "smiles_frag": "Br", "label_ar": "بروم (رابطة هالوجينية قوية)"},
    "I (Iodo -I)": {"atomic_num": 53, "smiles_frag": "I", "label_ar": "يود (رابطة هالوجينية/حجم كبير)"},
    "S (Thiol -SH)": {"atomic_num": 16, "smiles_frag": "S", "label_ar": "كبريت / ثيول (تساهمي/تنسيق معدني)"},
    "P (Phospho -PH2)": {"atomic_num": 15, "smiles_frag": "P", "label_ar": "فوسفور (تفاعل قطبي/تنسيقي)"},
    "CF3 (Trifluoromethyl)": {"atomic_num": None, "smiles_frag": "C(F)(F)F", "label_ar": "ثلاثي فلوروميثيل (نفاذية وانتقائية)"},
    "OCH3 (Methoxy)": {"atomic_num": None, "smiles_frag": "OC", "label_ar": "ميثوكسي (مستقبل هيدروجيني)"},
    "CN (Cyano)": {"atomic_num": None, "smiles_frag": "C#N", "label_ar": "سيانو (رابطة هيدروجينية/تفاعل تساهمي عكسي)"},
    "COOH (Carboxyl)": {"atomic_num": None, "smiles_frag": "C(=O)O", "label_ar": "كربوكسيل (رابطة أيونية/ملحية)"},
    "NO2 (Nitro)": {"atomic_num": None, "smiles_frag": "[N+](=O)[O-]", "label_ar": "نيترو (إلكتروستاتيكي/مستقبل قوي)"},
    "CONH2 (Amide)": {"atomic_num": None, "smiles_frag": "C(=O)N", "label_ar": "أميد (مانح ومستقبل هيدروجيني)"},
    "SO2NH2 (Sulfonamide)": {"atomic_num": None, "smiles_frag": "S(=O)(=O)N", "label_ar": "سلفوناميد (قوي مع الإنزيمات المعدنية وCOX-2)"},
    "Phenyl (-C6H5)": {"atomic_num": None, "smiles_frag": "c1ccccc1", "label_ar": "حلقة فينيل (تفاعل π-stacking كاره للماء)"},
}

ARABIC_ELEMENT_ALIASES = {
    "كربون": "C (Methyl -CH3)", "ميثيل": "C (Methyl -CH3)", "carbon": "C (Methyl -CH3)", "methyl": "C (Methyl -CH3)",
    "نيتروجين": "N (Amino -NH2)", "امين": "N (Amino -NH2)", "أمين": "N (Amino -NH2)", "nitrogen": "N (Amino -NH2)",
    "اكسجين": "O (Hydroxyl -OH)", "أكسجين": "O (Hydroxyl -OH)", "هيدروكسيل": "O (Hydroxyl -OH)", "oxygen": "O (Hydroxyl -OH)",
    "فلور": "F (Fluoro -F)", "fluorine": "F (Fluoro -F)", "fluoro": "F (Fluoro -F)",
    "كلور": "Cl (Chloro -Cl)", "chlorine": "Cl (Chloro -Cl)", "chloro": "Cl (Chloro -Cl)",
    "بروم": "Br (Bromo -Br)", "bromine": "Br (Bromo -Br)", "bromo": "Br (Bromo -Br)",
    "يود": "I (Iodo -I)", "iodine": "I (Iodo -I)", "iodo": "I (Iodo -I)",
    "كبريت": "S (Thiol -SH)", "سلفر": "S (Thiol -SH)", "ثيول": "S (Thiol -SH)", "sulfur": "S (Thiol -SH)",
    "فوسفور": "P (Phospho -PH2)", "phosphorus": "P (Phospho -PH2)",
    "سيانو": "CN (Cyano)", "كربوكسيل": "COOH (Carboxyl)", "اميد": "CONH2 (Amide)", "أميد": "CONH2 (Amide)",
    "ميثوكسي": "OCH3 (Methoxy)", "نيترو": "NO2 (Nitro)", "سلفوناميد": "SO2NH2 (Sulfonamide)",
    "فينيل": "Phenyl (-C6H5)", "cf3": "CF3 (Trifluoromethyl)",
}


def get_modifiable_atoms_list(smiles: str) -> list:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out = []
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        sym = a.GetSymbol()
        imp_h = a.GetTotalNumHs()
        if sym != "H":
            out.append({
                "atom_idx": idx,
                "symbol": sym,
                "label": f"Atom #{idx} ({sym}) — H={imp_h} | {'Aromatic' if a.GetIsAromatic() else 'Aliphatic'}",
                "has_free_h": imp_h > 0,
            })
    return out


def _attach_fragment_to_atom(base_smiles: str, target_atom_idx: int, frag_smiles: str) -> str:
    base_mol = Chem.MolFromSmiles(base_smiles)
    frag_mol = Chem.MolFromSmiles(frag_smiles)
    if base_mol is None or frag_mol is None:
        return ""
    if target_atom_idx < 0 or target_atom_idx >= base_mol.GetNumAtoms():
        return ""

    try:
        combo = Chem.CombineMols(base_mol, frag_mol)
        rw = Chem.RWMol(combo)
        frag_start_idx = base_mol.GetNumAtoms()
        rw.AddBond(target_atom_idx, frag_start_idx, Chem.BondType.SINGLE)
        new_mol = rw.GetMol()
        Chem.SanitizeMol(new_mol)
        return Chem.MolToSmiles(new_mol)
    except Exception:
        return ""


def _estimate_binding_affinity_pct(metrics: dict, protein_data: dict, added_label: str = "") -> float:
    if not metrics.get("valid"):
        return 0.0
    score = float(metrics.get("optimization_score", 50.0))
    qed_v = float(metrics.get("qed", 0.5))
    hbd = int(metrics.get("hbd", 0))
    hba = int(metrics.get("hba", 0))
    logp = float(metrics.get("logp", 2.0))
    tpsa = float(metrics.get("tpsa", 70.0))

    sites_text = " ".join(
        str(s.get("description", "")) + " " + " ".join(s.get("bond_types", []))
        for s in protein_data.get("binding_sites_structured", [])
    ).lower()

    bonus = 0.0
    if "hydrogen" in sites_text and (hbd >= 1 or hba >= 2):
        bonus += 6.0
    if "hydrophobic" in sites_text and 1.5 <= logp <= 4.0:
        bonus += 6.0
    if "electrostatic" in sites_text and ("COOH" in added_label or "NH2" in added_label or "NO2" in added_label):
        bonus += 5.0
    if "metal" in sites_text and ("SO2NH2" in added_label or "S (" in added_label or "COOH" in added_label):
        bonus += 6.0
    if 45.0 <= tpsa <= 110.0:
        bonus += 3.0

    est_pct = (score * 0.65) + (qed_v * 25.0) + bonus
    return round(max(10.0, min(98.5, est_pct)), 1)


def _describe_added_group_interaction(label: str, metrics: dict, base_metrics: dict) -> str:
    notes = []
    d_hbd = metrics.get("hbd", 0) - base_metrics.get("hbd", 0)
    d_hba = metrics.get("hba", 0) - base_metrics.get("hba", 0)
    d_logp = round(metrics.get("logp", 0) - base_metrics.get("logp", 0), 2)
    d_tpsa = round(metrics.get("tpsa", 0) - base_metrics.get("tpsa", 0), 2)

    if d_hbd > 0 or d_hba > 0:
        notes.append(f"زيادة قابلية الروابط الهيدروجينية (ΔHBD={d_hbd:+d}, ΔHBA={d_hba:+d})")
    if d_logp > 0.2:
        notes.append(f"تعزيز التفاعل الكاره للماء/فان دير فالس داخل الجيب (ΔLogP={d_logp:+.2f})")
    elif d_logp < -0.2:
        notes.append(f"تحسين الذائبية المائية وتقليل الارتباط غير النوعي (ΔLogP={d_logp:+.2f})")
    if d_tpsa != 0:
        notes.append(f"تغير القطبية السطحية (ΔTPSA={d_tpsa:+.1f} Å²)")

    if "F" in label or "Cl" in label or "Br" in label or "I" in label:
        notes.append("إضافة تفاعل هالوجيني محتمل وتحسين الثبات الاستقلابي")
    if "S (" in label or "CN" in label:
        notes.append("إمكانية تفاعل تساهمي عكسي أو تنسيق معدني مع الإنزيم")
    if "COOH" in label:
        notes.append("قدرة عالية على تكوين جسر ملحي (Salt Bridge) مع بقايا موجبة مثل Arg/Lys")
    if "Phenyl" in label:
        notes.append("دعم تفاعل π-π Stacking مع الأحماض الأمينية العطرية (Phe/Tyr/Trp)")

    return " | ".join(notes) if notes else "تحسين التكمّل الفراغي البسيط داخل الجيب"


def compute_modification_stability_index(metrics: dict, base_metrics: dict) -> dict:
    if not metrics or not metrics.get("valid"):
        return {"validity_score": 0.0, "stability_tier": "Invalid", "flags": ["Invalid SMILES / Sanitization failed"]}

    score = 85.0
    flags = []

    pains = metrics.get("pains", [])
    has_pains = bool(pains and pains != ["None (Clean)"])
    if has_pains:
        score -= 25.0
        flags.append("PAINS alert detected")

    violations = int(metrics.get("lipinski_violations", 0))
    if violations > 0:
        score -= violations * 14.0
        flags.append(f"Lipinski violations: {violations}")

    mw = float(metrics.get("mw", 0.0))
    if mw > 550:
        score -= 12.0
        flags.append("High MW (>550 Da)")

    logp = float(metrics.get("logp", 0.0))
    if logp > 5.0 or logp < -1.0:
        score -= 10.0
        flags.append("Extreme LogP")

    d_logp = abs(float(metrics.get("logp", 0.0)) - float(base_metrics.get("logp", 0.0)))
    if d_logp > 2.0:
        score -= 8.0
        flags.append(f"Large ΔLogP ({d_logp:.2f})")

    qed_v = float(metrics.get("qed", 0.5))
    score += (qed_v - 0.5) * 20.0

    validity_score = round(max(0.0, min(100.0, score)), 1)
    if validity_score >= 75.0:
        tier = "High (مستقر نسبياً)"
    elif validity_score >= 50.0:
        tier = "Moderate (يحتاج مراجعة)"
    else:
        tier = "Caution (مخاطر عالية)"

    return {
        "validity_score": validity_score,
        "stability_tier": tier,
        "flags": flags if flags else ["Clean medicinal chemistry profile"],
    }


def run_interactive_mod_agent(
    command_text: str,
    base_compound: dict,
    target_atom_idx: int,
    protein_data: dict,
    top_n: int = 10,
) -> dict:
    base_smiles = base_compound.get("smiles", "")
    if not base_smiles or not base_compound.get("valid"):
        return {"ok": False, "error": "المركب الأساسي لا يحتوي على صيغة SMILES صالحة للتعديل الذري."}

    cmd_lower = (command_text or "").strip().lower()
    is_sweep_all = any(
        k in cmd_lower
        for k in ["كل العناصر", "كل انواع العناصر", "جميع العناصر", "all elements", "sweep", "جرب الكل", "كل الذرات"]
    )

    selected_keys = []
    if is_sweep_all:
        selected_keys = list(ELEMENT_AND_GROUP_LIBRARY.keys())
    else:
        for alias, lib_key in ARABIC_ELEMENT_ALIASES.items():
            if alias in cmd_lower and lib_key not in selected_keys:
                selected_keys.append(lib_key)
        if not selected_keys:
            selected_keys = list(ELEMENT_AND_GROUP_LIBRARY.keys())

    base_binding_pct = _estimate_binding_affinity_pct(base_compound, protein_data, "Baseline")
    results = []

    for lib_key in selected_keys:
        meta = ELEMENT_AND_GROUP_LIBRARY[lib_key]
        new_smiles = _attach_fragment_to_atom(base_smiles, target_atom_idx, meta["smiles_frag"])
        if not new_smiles:
            continue
        metrics = compute_rdkit_metrics(
            name=f"{base_compound.get('name', 'Base')} + {lib_key} @Atom#{target_atom_idx}",
            smiles=new_smiles,
            role="Interactive Modification",
        )
        if not metrics.get("valid"):
            continue
        stability = compute_modification_stability_index(metrics, base_compound)
        metrics["validity_score"] = stability["validity_score"]
        metrics["stability_tier"] = stability["stability_tier"]
        metrics["stability_flags"] = stability["flags"]

        est_bind = _estimate_binding_affinity_pct(metrics, protein_data, lib_key)
        metrics["added_group"] = lib_key
        metrics["target_atom_idx"] = target_atom_idx
        metrics["estimated_binding_pct"] = est_bind
        metrics["delta_binding_pct"] = round(est_bind - base_binding_pct, 1)
        metrics["delta_logp"] = round(metrics["logp"] - base_compound.get("logp", 0.0), 2)
        metrics["delta_qed"] = round(metrics["qed"] - base_compound.get("qed", 0.0), 3)
        metrics["interaction_detail"] = _describe_added_group_interaction(lib_key, metrics, base_compound)
        results.append(metrics)

    results.sort(
        key=lambda x: (
            x.get("estimated_binding_pct", 0.0) * 0.7 + x.get("validity_score", 0.0) * 0.3,
            x.get("optimization_score", 0.0),
        ),
        reverse=True,
    )
    top_results = results[:top_n]

    return {
        "ok": True,
        "mode": "All-Elements Sweep (فحص شامل لكل العناصر)" if is_sweep_all else "Targeted Modification (تعديل موجّه)",
        "command_text": command_text,
        "target_atom_idx": target_atom_idx,
        "base_binding_pct": base_binding_pct,
        "total_generated": len(results),
        "top_candidates": top_results,
    }

    