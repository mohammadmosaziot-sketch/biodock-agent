import json
import streamlit as st
import streamlit.components.v1 as components
from agents import run_autonomous_biodock_agent
from tools import (
    assess_suboptimal_utilization,
    build_complex_3d_payload,
    get_modifiable_atoms_list,
    run_interactive_mod_agent,
)

st.set_page_config(
    page_title="BioDock Agent — Autonomous Drug Discovery & Target Platform",
    page_icon="🧬",
    layout="wide",
)


def render_3d_molecule(sdf_block: str, height: int = 300):
    if not sdf_block:
        st.info("3D small-molecule conformer applies to SMILES compounds. / المجسم ثلاثي الأبعاد متاح للمركبات الكيميائية ذات صيغة SMILES.")
        return
    escaped_sdf = sdf_block.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")
    html_code = f"""
    <div id="mol3d_viewer" style="width: 100%; height: {height}px; position: relative; border-radius: 8px; overflow: hidden;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
        (function() {{
            const element = document.getElementById("mol3d_viewer");
            const viewer = $3Dmol.createViewer(element, {{ backgroundColor: "#0e1117" }});
            const sdfData = `{escaped_sdf}`;
            viewer.addModel(sdfData, "sdf");
            viewer.setStyle({{}}, {{ stick: {{ radius: 0.16 }}, sphere: {{ scale: 0.28 }} }});
            viewer.zoomTo();
            viewer.render();
        }})();
    </script>
    """
    components.html(html_code, height=height + 10)


def render_3d_pdb_with_sites(pdb_id: str, highlight_residues: list, highlight_sites: bool = True, height: int = 300):
    if not pdb_id or pdb_id == "None":
        st.info("No PDB ID available for 3D protein view / لا يتوفر معرف PDB للعرض ثلاثي الأبعاد.")
        return
    res_list = highlight_residues if (highlight_sites and highlight_residues) else []
    res_json = json.dumps(res_list)
    html_code = f"""
    <div id="pdb3d_viewer" style="width: 100%; height: {height}px; position: relative; border-radius: 8px; overflow: hidden;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
        (function() {{
            const element = document.getElementById("pdb3d_viewer");
            const viewer = $3Dmol.createViewer(element, {{ backgroundColor: "#0e1117" }});
            const siteResi = {res_json};
            $3Dmol.download("pdb:{pdb_id}", viewer, {{}}, function() {{
                viewer.setStyle({{}}, {{ cartoon: {{ color: "#4a90e2", opacity: 0.75 }} }});
                if (siteResi.length > 0) {{
                    viewer.setStyle({{ resi: siteResi }}, {{
                        cartoon: {{ color: "#ff5252" }},
                        stick: {{ colorscheme: "orangeCarbon", radius: 0.24 }}
                    }});
                    viewer.zoomTo({{ resi: siteResi }});
                }} else {{
                    viewer.zoomTo();
                }}
                viewer.render();
            }});
        }})();
    </script>
    """
    components.html(html_code, height=height + 10)


def render_3d_docking_complex_pro(
    payload: dict,
    protein_data: dict,
    protein_style: str = "Chemistry + Cartoon + Surface",
    ligand_style: str = "CPK Sticks & Spheres",
    show_pocket_cage: bool = True,
    show_labels: bool = True,
    show_whole_enzyme_sites: bool = True,
    show_reactive_heads: bool = True,
    show_residue_spheres: bool = True,
    active_bond_types: list = None,
    focused_residue: int = None,
    enzyme_offset: tuple = (0.0, 0.0, 0.0),
    enzyme_rot: tuple = (0.0, 0.0, 0.0),
    ligand_offset: tuple = (0.0, 0.0, 0.0),
    ligand_rot: tuple = (0.0, 0.0, 0.0),
    height: int = 620,
    viewer_id: str = "dock_viewer_pro_v2",
):
    pdb_id = payload.get("pdb_id")
    if not pdb_id or pdb_id == "None":
        st.info("لا يتوفر معرف PDB لبناء المشهد ثلاثي الأبعاد للمعقد.")
        return

    active_bonds = set(
        active_bond_types
        or ["hydrogen_bond", "hydrophobic", "electrostatic", "metal_coordination"]
    )
    filtered_interactions = [
        item for item in payload.get("interactions", [])
        if item.get("type") in active_bonds
    ]
    filtered_atom_bonds = [
        b for b in payload.get("atom_bonds", [])
        if b.get("type") in active_bonds
    ]

    pdb_struct = protein_data.get("pdb_structure_analysis", {})
    pocket_residues = pdb_struct.get("pocket_residues", [])
    sites_structured = protein_data.get("binding_sites_structured", [])

    pBox = payload.get("pocket_box", {})
    center = pBox.get("center", [0.0, 0.0, 0.0])

    chem_color_map = {}
    annotated_resi = set(payload.get("highlight_residues", []))
    for r in pocket_residues:
        rn = r.get("res_num")
        cc = (r.get("chem_class") or "").lower()
        if "negatively" in cc:
            chem_color_map[rn] = "#FF4081"
        elif "positively" in cc:
            chem_color_map[rn] = "#2979FF"
        elif "polar" in cc:
            chem_color_map[rn] = "#00E5FF"
        else:
            chem_color_map[rn] = "#B388FF"
        if r.get("in_annotated_site"):
            annotated_resi.add(rn)

    site_markers = []
    for s in sites_structured[:8]:
        nums = s.get("residue_numbers") or []
        if nums:
            stype = (s.get("site_type") or "").lower()
            color = "#FF9100" if "mutagenesis" in stype else "#00E676"
            site_markers.append({
                "res_num": nums[0],
                "label": f"[{s.get('site_type')}] {s.get('position')}: {(s.get('description') or '')[:32]}",
                "color": color,
            })

    sdf_escaped = (
        payload.get("sdf_block", "")
        .replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("$", "\\$")
    )

    html_code = f"""
    <div id="{viewer_id}" style="width: 100%; height: {height}px; position: relative; border-radius: 12px; overflow: hidden; border: 1px solid #2e384d;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
        (function() {{
            const el = document.getElementById("{viewer_id}");
            const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#060911" }});

            const siteResi = {json.dumps(sorted(annotated_resi))};
            const chemColorMap = {json.dumps(chem_color_map)};
            const pocketResidues = {json.dumps(pocket_residues[:60])};
            const siteMarkers = {json.dumps(site_markers)};
            const focusedRes = {json.dumps(focused_residue)};
            const pBox = {json.dumps(pBox)};
            const center = {json.dumps(center)};
            const interactions = {json.dumps(filtered_interactions)};
            const atomBonds = {json.dumps(filtered_atom_bonds)};
            const reactiveHeads = {json.dumps(payload.get("reactive_heads", []))};
            const wholeSites = {json.dumps(payload.get("whole_enzyme_sites", []))};
            const sdfData = `{sdf_escaped}`;

            const proteinStyle = {json.dumps(protein_style)};
            const ligandStyle = {json.dumps(ligand_style)};
            const showCage = {json.dumps(show_pocket_cage)};
            const showLabels = {json.dumps(show_labels)};
            const showWholeSites = {json.dumps(show_whole_enzyme_sites)};
            const showHeads = {json.dumps(show_reactive_heads)};
            const showResSpheres = {json.dumps(show_residue_spheres)};

            const enzOff = {json.dumps(list(enzyme_offset))};
            const enzRot = {json.dumps(list(enzyme_rot))};
            const ligOff = {json.dumps(list(ligand_offset))};
            const ligRot = {json.dumps(list(ligand_rot))};

            const elemColor = {{
                "H": "#FFFFFF", "C": "#90A4AE", "O": "#FF3B30", "N": "#2979FF",
                "S": "#FFD600", "P": "#FF9100", "F": "#00E676", "CL": "#00C853",
                "BR": "#8D4E2A", "I": "#6A1B9A"
            }};

            function deg2rad(d) {{ return d * Math.PI / 180.0; }}
            function rotPoint(x, y, z, rx, ry, rz) {{
                let c = Math.cos(deg2rad(rx)), s = Math.sin(deg2rad(rx));
                let y1 = y * c - z * s, z1 = y * s + z * c, x1 = x;
                c = Math.cos(deg2rad(ry)); s = Math.sin(deg2rad(ry));
                let x2 = x1 * c + z1 * s, z2 = -x1 * s + z1 * c, y2 = y1;
                c = Math.cos(deg2rad(rz)); s = Math.sin(deg2rad(rz));
                let x3 = x2 * c - y2 * s, y3 = x2 * s + y2 * c, z3 = z2;
                return [x3, y3, z3];
            }}

            function transformProteinPoint(pt) {{
                const [rx, ry, rz] = rotPoint(
                    pt[0] - center[0], pt[1] - center[1], pt[2] - center[2],
                    enzRot[0], enzRot[1], enzRot[2]
                );
                return [rx + center[0] + enzOff[0], ry + center[1] + enzOff[1], rz + center[2] + enzOff[2]];
            }}

            function drawPocketCage(box) {{
                if (!showCage || !box || !box.min || !box.max) return;
                const [x0, y0, z0] = box.min;
                const [x1, y1, z1] = box.max;
                const corners = [
                    [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                    [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]
                ].map(transformProteinPoint);
                const edges = [
                    [0,1],[1,2],[2,3],[3,0],
                    [4,5],[5,6],[6,7],[7,4],
                    [0,4],[1,5],[2,6],[3,7]
                ];
                edges.forEach(function(e) {{
                    const a = corners[e[0]], b = corners[e[1]];
                    viewer.addLine({{
                        start: {{x: a[0], y: a[1], z: a[2]}},
                        end: {{x: b[0], y: b[1], z: b[2]}},
                        color: "#00E5FF", dashed: true
                    }});
                }});
            }}

            $3Dmol.download("pdb:{pdb_id}", viewer, {{}}, function() {{
                const protModel = viewer.getModel(0);
                if (protModel) {{
                    const patoms = protModel.selectedAtoms({{}});
                    patoms.forEach(a => {{
                        const tp = transformProteinPoint([a.x, a.y, a.z]);
                        a.x = tp[0]; a.y = tp[1]; a.z = tp[2];
                    }});
                    protModel.setCoordinates(patoms);
                }}

                if (proteinStyle === "Focus Pocket Only") {{
                    viewer.setStyle({{}}, {{ cartoon: {{ color: "#283548", opacity: 0.14 }} }});
                }} else if (proteinStyle === "Chain Colored") {{
                    viewer.setStyle({{}}, {{ cartoon: {{ colorscheme: "chain", opacity: 0.85 }} }});
                }} else {{
                    viewer.setStyle({{}}, {{ cartoon: {{ color: "#5c7cfa", opacity: 0.72 }} }});
                }}

                Object.keys(chemColorMap).forEach(function(k) {{
                    const rn = parseInt(k, 10);
                    const col = chemColorMap[k];
                    viewer.setStyle({{ resi: rn }}, {{
                        cartoon: {{ color: col, opacity: 0.96 }},
                        stick: {{ color: col, radius: 0.22 }}
                    }});
                }});

                if (focusedRes) {{
                    viewer.setStyle({{ resi: focusedRes }}, {{
                        cartoon: {{ color: "#FFD600", opacity: 1.0 }},
                        stick: {{ color: "#FFD600", radius: 0.36 }}
                    }});
                }}

                if (proteinStyle === "Chemistry + Cartoon + Surface" && siteResi.length > 0) {{
                    viewer.addSurface($3Dmol.SurfaceType.VDW, {{
                        opacity: 0.20, color: "#ff8a65"
                    }}, {{ resi: siteResi }});
                }}

                if (showResSpheres && protModel && pocketResidues.length > 0) {{
                    pocketResidues.slice(0, 36).forEach(function(r) {{
                        const sel = protModel.selectedAtoms({{ resi: r.res_num, chain: r.chain }});
                        if (sel && sel.length > 0) {{
                            const a0 = sel[0];
                            const col = chemColorMap[String(r.res_num)] || "#90A4AE";
                            viewer.addSphere({{
                                center: {{ x: a0.x, y: a0.y, z: a0.z }},
                                radius: r.in_annotated_site ? 1.05 : 0.62,
                                color: col,
                                alpha: r.in_annotated_site ? 0.68 : 0.35
                            }});
                            if (showLabels && r.in_annotated_site) {{
                                viewer.addLabel(`${{r.res3}}${{r.res_num}} (${{r.chain}})`, {{
                                    position: {{ x: a0.x, y: a0.y, z: a0.z }},
                                    backgroundColor: "#0f172a",
                                    fontColor: col,
                                    fontSize: 10,
                                    showBackground: true
                                }});
                            }}
                        }}
                    }});
                }}

                if (showWholeSites && wholeSites.length > 0) {{
                    wholeSites.forEach(function(s) {{
                        const wp = transformProteinPoint(s.coord);
                        viewer.addSphere({{
                            center: {{ x: wp[0], y: wp[1], z: wp[2] }},
                            radius: 1.15, color: s.color, alpha: 0.55
                        }});
                    }});
                }}

                if (showLabels && protModel && siteMarkers.length > 0) {{
                    siteMarkers.slice(0, 5).forEach(function(m) {{
                        const sel = protModel.selectedAtoms({{ resi: m.res_num }});
                        if (sel && sel.length > 0) {{
                            const a0 = sel[0];
                            viewer.addLabel(m.label, {{
                                position: {{ x: a0.x, y: a0.y, z: a0.z }},
                                backgroundColor: "#111827",
                                fontColor: m.color,
                                fontSize: 10,
                                showBackground: true
                            }});
                        }}
                    }});
                }}

                const ligCenter = transformProteinPoint(center);

                if (sdfData && sdfData.trim().length > 0) {{
                    const ligModel = viewer.addModel(sdfData, "sdf");
                    const scaleFactor = (ligandStyle === "Spacefill (Sphere Scale)") ? 0.52 : 0.35;
                    viewer.setStyle({{ model: ligModel }}, {{
                        stick: {{
                            colorfunc: function(atom) {{
                                const e = (atom.elem || "C").toUpperCase();
                                return elemColor[e] || "#00e5ff";
                            }},
                            radius: 0.29
                        }},
                        sphere: {{
                            colorfunc: function(atom) {{
                                const e = (atom.elem || "C").toUpperCase();
                                return elemColor[e] || "#00e5ff";
                            }},
                            scale: scaleFactor
                        }}
                    }});

                    const atoms = ligModel.selectedAtoms({{}});
                    if (atoms.length > 0) {{
                        let sx = 0, sy = 0, sz = 0;
                        atoms.forEach(a => {{ sx += a.x; sy += a.y; sz += a.z; }});
                        const mx = sx / atoms.length, my = sy / atoms.length, mz = sz / atoms.length;

                        atoms.forEach(a => {{
                            const rp = rotPoint(a.x - mx, a.y - my, a.z - mz, ligRot[0], ligRot[1], ligRot[2]);
                            a.x = rp[0] + ligCenter[0] + ligOff[0];
                            a.y = rp[1] + ligCenter[1] + ligOff[1];
                            a.z = rp[2] + ligCenter[2] + ligOff[2];
                        }});
                        ligModel.setCoordinates(atoms);

                        if (showHeads && reactiveHeads.length > 0) {{
                            reactiveHeads.slice(0, 8).forEach(function(h, idx) {{
                                const targetAtom = atoms[h.atom_idx % atoms.length];
                                viewer.addSphere({{
                                    center: {{ x: targetAtom.x, y: targetAtom.y, z: targetAtom.z }},
                                    radius: 0.88, color: h.color, alpha: 0.44
                                }});
                                if (showLabels && idx < 4) {{
                                    viewer.addLabel(h.label, {{
                                        position: {{ x: targetAtom.x, y: targetAtom.y, z: targetAtom.z }},
                                        backgroundColor: "#0f172a",
                                        fontColor: h.color,
                                        fontSize: 10,
                                        showBackground: true
                                    }});
                                }}
                            }});
                        }}
                    }}
                }}

                const ligActual = [
                    ligCenter[0] + ligOff[0],
                    ligCenter[1] + ligOff[1],
                    ligCenter[2] + ligOff[2]
                ];
                atomBonds.forEach(function(b) {{
                    const tp = transformProteinPoint(b.pocket_coord);
                    viewer.addCylinder({{
                        start: {{ x: ligActual[0], y: ligActual[1], z: ligActual[2] }},
                        end: {{ x: tp[0], y: tp[1], z: tp[2] }},
                        radius: 0.16, color: b.color, dashed: true
                    }});
                }});

                interactions.forEach(function(item) {{
                    const s = transformProteinPoint(item.start);
                    const e = transformProteinPoint(item.end);
                    viewer.addCylinder({{
                        start: {{ x: s[0], y: s[1], z: s[2] }},
                        end: {{ x: e[0], y: e[1], z: e[2] }},
                        radius: 0.14, color: item.color, dashed: true
                    }});
                }});

                drawPocketCage(pBox);

                viewer.zoomTo({{}}, 500);
                viewer.zoom(0.78);
                viewer.render();
            }});
        }})();
    </script>
    """
    components.html(html_code, height=height + 18)


def render_bilingual_block(section_dict: dict, lang_mode: str):
    if not isinstance(section_dict, dict):
        st.write(str(section_dict))
        return
    ar_txt = section_dict.get("ar", "") or ""
    en_txt = section_dict.get("en", "") or ""

    if lang_mode == "العربية (Arabic)":
        st.markdown(ar_txt or en_txt)
    elif lang_mode == "English":
        st.markdown(en_txt or ar_txt)
    else:
        col_ar, col_en = st.columns(2)
        with col_ar:
            st.markdown("**🇸🇦 العربية**")
            st.markdown(ar_txt if ar_txt else "_غير متوفر_")
        with col_en:
            st.markdown("**🇬🇧 English**")
            st.markdown(en_txt if en_txt else "_Not available_")


st.title("🧬 BioDock Autonomous Agent")
st.caption(
    "Multi-Round Self-Correcting AI Agent (Hypothesis -> Generation 1 -> Self-Critique -> Generation 2 Refinement)"
)

st.warning(
    "⚠️ Computational Screening Disclaimer: Results are in silico computational estimates for research and evaluation purposes, "
    "not clinical medical advice. | تنويه علمي: هذه النتائج تقديرات حاسوبية أولية لأغراض البحث والتقييم وليست استشارة طبية سريرية."
)

with st.sidebar:
    st.header("⚙️ Control Panel / لوحة التحكم")
    lang_mode = st.radio(
        "Display Language / لغة العرض",
        ["Both (عربي + English)", "العربية (Arabic)", "English"],
        index=0,
    )
    protein_query = st.text_input("Target Protein / Surface Antigen / الهدف البروتيني", value="COX-2 human")
    compound_input = st.text_input(
        "Compound, Peptide, or CAR-T Construct / المركب أو الببتيد أو بناء CAR-T",
        value="Celecoxib",
    )
    modality = st.selectbox(
        "Entity Type / نوع العلاج أو المركب",
        ["auto", "small_molecule", "biologic_peptide", "engineered_tcell"],
        index=0,
    )

    run_btn = st.button("🚀 Run Autonomous Agent / تشغيل الوكيل المستقل", type="primary", width="stretch")

    st.divider()
    st.markdown("**Standalone Presets / أمثلة مستقلة جاهزة:**")
    st.markdown("- **Small Molecule:** `COX-2 human` + `Celecoxib`")
    st.markdown("- **Engineered T-Cell (CAR-T):** `CD19 human` + `Anti-CD19 CAR-T (scFv-CD8a-4-1BB-CD3z)`")
    st.markdown("- **Biologic Peptide:** `ACE2 human` + `IEEQTKT`")

if run_btn:
    if not protein_query.strip() or not compound_input.strip():
        st.warning("Please enter both a target protein/antigen and an entity. / يرجى إدخال الهدف البروتيني والمركب أو البناء الحيوي.")
    else:
        with st.spinner("Running multi-round autonomous loop (Explore -> Gen 1 -> Self-Critique -> Gen 2)..."):
            try:
                st.session_state["biodock_out"] = run_autonomous_biodock_agent(
                    protein_query=protein_query.strip(),
                    compound_input=compound_input.strip(),
                    modality=modality,
                )
            except Exception as exc:
                st.error(f"Error during execution / حدث أثناء التشغيل: {exc}")

out = st.session_state.get("biodock_out")

if out:
    report = out.get("report", {})
    p_data = out.get("protein_data", {})
    c_data = out.get("compound_data", {})
    candidates = out.get("evaluated_candidates", [])
    reasoning_log = out.get("reasoning_log", [])
    trace = out.get("tool_trace", [])
    detected_mod = c_data.get("modality", "unknown")

    utilization = assess_suboptimal_utilization(c_data, p_data)
    if utilization["is_suboptimal"]:
        st.warning(
            f"⚠️ تنبيه ملاءمة الهدف (تقدير حاسوبي أولي): البروتين الحالي لا يحقق أقصى استفادة من هذا المركب "
            f"(نسبة التقدير: {utilization['estimated_utilization_pct']}%) — "
            + " | ".join(utilization["reasons_ar"])
        )

    best_candidate = None
    valid_candidates = [x for x in candidates if x.get("modality") == "small_molecule" and x.get("valid")]
    if valid_candidates:
        best_candidate = max(valid_candidates, key=lambda x: x.get("optimization_score", 0))
        st.success(
            f"✨ المركب المرشّح الأعلى ملاءمة وارتباطاً (تقدير حاسوبي): **{best_candidate.get('name')}** "
            f"(Score: {best_candidate.get('optimization_score')} | QED: {best_candidate.get('qed')})"
        )

    selected_pdb_sim = (p_data.get("pdb_ids") or ["None"])[0]
    active_compound = best_candidate or c_data
    active_sdf = active_compound.get("sdf_3d", "")
    all_bonds = [b for s in p_data.get("binding_sites_structured", []) for b in s.get("bond_types", [])]

    complex_payload = build_complex_3d_payload(
        pdb_id=selected_pdb_sim,
        sdf_block=active_sdf,
        highlight_residues=p_data.get("highlight_residues", []),
        bond_types=all_bonds,
        compound_data=active_compound,
    )
    sm = complex_payload.get("scale_metrics", {})

    st.subheader("🧊 BioDock 3D Interactive Manipulation Studio (Independent Enzyme & Ligand)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pocket Span / اتساع الجيب", f"{sm.get('pocket_span_a', '-')} Å")
    k2.metric("Ligand Radius / نصف قطر المركب", f"{sm.get('est_ligand_radius_a', '-')} Å")
    k3.metric("Pocket Occupancy / إشغال الجيب", f"{sm.get('pocket_occupancy_pct', '-')}%")
    k4.metric("PDB Residues Parsed", p_data.get("pdb_structure_analysis", {}).get("residues_count", 0))

    ctrl_col, view_col = st.columns([1.15, 2.85])

    with ctrl_col:
        st.markdown("#### 🎛️ تحكم مستقل (بدون إعادة تشغيل)")
        manip_target = st.radio("ماذا تحرّك؟", ["المركب (Ligand)", "الإنزيم (Enzyme)", "كلاهما"], index=0)

        if st.button("↩️ إعادة ضبط الإزاحة والدوران", width="stretch"):
            for k in ["lx", "ly", "lz", "lrx", "lry", "lrz", "ex", "ey", "ez", "erx", "ery", "erz"]:
                st.session_state[k] = 0.0
            st.rerun()

        if manip_target in {"المركب (Ligand)", "كلاهما"}:
            st.caption("إزاحة ودوران المركب (Å / deg)")
            lx = st.slider("Ligand X", -18.0, 18.0, float(st.session_state.get("lx", 0.0)), 0.5, key="lx")
            ly = st.slider("Ligand Y", -18.0, 18.0, float(st.session_state.get("ly", 0.0)), 0.5, key="ly")
            lz = st.slider("Ligand Z", -18.0, 18.0, float(st.session_state.get("lz", 0.0)), 0.5, key="lz")
            lrx = st.slider("Ligand Rot X", -180.0, 180.0, float(st.session_state.get("lrx", 0.0)), 5.0, key="lrx")
            lry = st.slider("Ligand Rot Y", -180.0, 180.0, float(st.session_state.get("lry", 0.0)), 5.0, key="lry")
            lrz = st.slider("Ligand Rot Z", -180.0, 180.0, float(st.session_state.get("lrz", 0.0)), 5.0, key="lrz")
        else:
            lx = float(st.session_state.get("lx", 0.0))
            ly = float(st.session_state.get("ly", 0.0))
            lz = float(st.session_state.get("lz", 0.0))
            lrx = float(st.session_state.get("lrx", 0.0))
            lry = float(st.session_state.get("lry", 0.0))
            lrz = float(st.session_state.get("lrz", 0.0))

        if manip_target in {"الإنزيم (Enzyme)", "كلاهما"}:
            st.caption("إزاحة ودوران الإنزيم (Å / deg)")
            ex = st.slider("Enzyme X", -18.0, 18.0, float(st.session_state.get("ex", 0.0)), 0.5, key="ex")
            ey = st.slider("Enzyme Y", -18.0, 18.0, float(st.session_state.get("ey", 0.0)), 0.5, key="ey")
            ez = st.slider("Enzyme Z", -18.0, 18.0, float(st.session_state.get("ez", 0.0)), 0.5, key="ez")
            erx = st.slider("Enzyme Rot X", -180.0, 180.0, float(st.session_state.get("erx", 0.0)), 5.0, key="erx")
            ery = st.slider("Enzyme Rot Y", -180.0, 180.0, float(st.session_state.get("ery", 0.0)), 5.0, key="ery")
            erz = st.slider("Enzyme Rot Z", -180.0, 180.0, float(st.session_state.get("erz", 0.0)), 5.0, key="erz")
        else:
            ex = float(st.session_state.get("ex", 0.0))
            ey = float(st.session_state.get("ey", 0.0))
            ez = float(st.session_state.get("ez", 0.0))
            erx = float(st.session_state.get("erx", 0.0))
            ery = float(st.session_state.get("ery", 0.0))
            erz = float(st.session_state.get("erz", 0.0))

        pocket_res = p_data.get("pdb_structure_analysis", {}).get("pocket_residues", [])
        res_choices = {"الكل (بدون تركيز فردي)": None}
        for r in pocket_res[:30]:
            label = f"{r.get('res3')}{r.get('res_num')} ({r.get('chain')}) — {r.get('chem_class')}"
            res_choices[label] = r.get("res_num")
        focused_label = st.selectbox("تركيز على بقية من PDB", list(res_choices.keys()))
        focused_residue = res_choices[focused_label]

    with view_col:
        c_opt1, c_opt2, c_opt3, c_opt4 = st.columns(4)
        protein_style = c_opt1.selectbox("Enzyme Style", ["Chemistry + Cartoon + Surface", "Chain Colored", "Focus Pocket Only"])
        ligand_style = c_opt2.selectbox("Ligand Style", ["CPK Sticks & Spheres", "Spacefill (Sphere Scale)"])
        show_pocket_cage = c_opt3.checkbox("Pocket Box", value=True)
        show_labels = c_opt4.checkbox("3D Labels", value=True)

        c_opt5, c_opt6, c_opt7 = st.columns(3)
        show_whole_enzyme_sites = c_opt5.checkbox("Whole-Enzyme Sites", value=True)
        show_reactive_heads = c_opt6.checkbox("Ligand Reactive Heads", value=True)
        show_residue_spheres = c_opt7.checkbox("PDB Residue Chemistry Spheres", value=True)

        active_bonds = st.multiselect(
            "Interaction Bond Layers / طبقات الروابط",
            ["hydrogen_bond", "hydrophobic", "electrostatic", "metal_coordination"],
            default=["hydrogen_bond", "hydrophobic", "electrostatic", "metal_coordination"],
        )

        render_3d_docking_complex_pro(
            payload=complex_payload,
            protein_data=p_data,
            protein_style=protein_style,
            ligand_style=ligand_style,
            show_pocket_cage=show_pocket_cage,
            show_labels=show_labels,
            show_whole_enzyme_sites=show_whole_enzyme_sites,
            show_reactive_heads=show_reactive_heads,
            show_residue_spheres=show_residue_spheres,
            active_bond_types=active_bonds,
            focused_residue=focused_residue,
            enzyme_offset=(ex, ey, ez),
            enzyme_rot=(erx, ery, erz),
            ligand_offset=(lx, ly, lz),
            ligand_rot=(lrx, lry, lrz),
            height=620,
            viewer_id="dock_viewer_main",
        )

    with st.expander("🧾 دليل الألوان والروابط والرؤوس التفاعلية (مربوطة بالمشهد)"):
        st.markdown("- **كيمياء بقايا PDB:** سالب الشحنة (`#FF4081`)، موجب الشحنة (`#2979FF`)، قطبي متعادل (`#00E5FF`)، كاره للماء (`#B388FF`).")
        st.markdown("- **رؤوس المركب والروابط:** H-Bond سماوي (`#00E5FF`)، Hydrophobic بنفسجي (`#D500F9`)، Electrostatic وردي (`#FF4081`)، Covalent/Thiol برتقالي (`#FF9100`)، Metal ذهبي (`#FFC400`).")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**رؤوس التفاعل على المركب:**")
            st.dataframe(complex_payload.get("reactive_heads", []), width="stretch")
        with t2:
            st.markdown("**الذرات المتفاعلة والروابط:**")
            st.dataframe(complex_payload.get("atom_bonds", []), width="stretch")

    st.divider()
    st.subheader("🧪 وكيل التعديل الذري التفاعلي (Interactive Atom & Element Agent)")
    st.caption(
        "أعطِ الوكيل أمراً مباشراً لتعديل المركب عند ذرة محددة — مثال: "
        "\"ضيفلي ذرة فلور هون\" أو \"ضيفلي كل انواع العناصر في هذا المكان واحسبلي نسبة الارتباط واعطيني اقوى عشرة\"."
    )

    base_smiles_for_edit = c_data.get("smiles", "")
    atom_options = get_modifiable_atoms_list(base_smiles_for_edit) if base_smiles_for_edit else []

    if atom_options:
        ec1, ec2, ec3 = st.columns([1.2, 2.2, 0.8])
        atom_labels = {a["label"]: a["atom_idx"] for a in atom_options}
        chosen_atom_label = ec1.selectbox("اختر رقم الذرة للتعديل:", list(atom_labels.keys()), key="mod_atom_sel")
        chosen_atom_idx = atom_labels[chosen_atom_label]

        user_mod_cmd = ec2.text_input(
            "أمر التعديل للوكيل:",
            value="ضيفلي كل انواع العناصر في هذا المكان واحسبلي نسبة الارتباط واعطيني اقوى عشرة",
            key="mod_cmd_text",
        )
        ec3.markdown("<br>", unsafe_allow_html=True)
        exec_mod_btn = ec3.button("⚡ نفّذ التعديل", type="primary", width="stretch")

        if exec_mod_btn:
            with st.spinner("الوكيل يضيف الذرات، يحسب التفاعلات، ويبني مجسمات 3D لكل مركب..."):
                st.session_state["interactive_mod_out"] = run_interactive_mod_agent(
                    command_text=user_mod_cmd,
                    base_compound=c_data,
                    target_atom_idx=chosen_atom_idx,
                    protein_data=p_data,
                    top_n=10,
                )

        mod_out = st.session_state.get("interactive_mod_out")
        if mod_out and mod_out.get("ok"):
            st.success(
                f"✅ {mod_out['mode']} | تم توليد وتقييم **{mod_out['total_generated']}** مركباً "
                f"عند الذرة **#{mod_out['target_atom_idx']}** | نسبة الارتباط التقديرية للمركب الأصلي: **{mod_out['base_binding_pct']}%**"
            )

            top_list = mod_out.get("top_candidates", [])
            comp_rows = [
                {
                    "الترتيب": f"#{i+1}",
                    "العنصر/المجموعة المضافة": m.get("added_group"),
                    "نسبة الارتباط التقديرية %": m.get("estimated_binding_pct"),
                    "الفرق عن الأصلي (Δ%)": m.get("delta_binding_pct"),
                    "الصلاحية والثبات": f"{m.get('validity_score', '-')} ({m.get('stability_tier', '-')})",
                    "MW": m.get("mw"),
                    "LogP (Δ)": f"{m.get('logp')} ({m.get('delta_logp'):+})",
                    "TPSA": m.get("tpsa"),
                    "QED (Δ)": f"{m.get('qed')} ({m.get('delta_qed'):+})",
                    "تفصيل آلية التفاعل": m.get("interaction_detail"),
                }
                for i, m in enumerate(top_list)
            ]
            st.markdown("#### 🏆 أقوى 10 تعديلات مقارنة بالمركب الأصلي")
            st.dataframe(comp_rows, width="stretch")

            judge_summary = {
                "target_protein": p_data.get("protein_name", protein_query),
                "pdb_id": selected_pdb_sim,
                "baseline_compound": c_data.get("name"),
                "baseline_smiles": c_data.get("smiles"),
                "baseline_estimated_binding_pct": mod_out.get("base_binding_pct"),
                "target_atom_idx": mod_out.get("target_atom_idx"),
                "command": mod_out.get("command_text"),
                "disclaimer": "In silico computational screening estimates only; not experimental Kd/IC50 or clinical advice.",
                "top_10_modifications": [
                    {
                        "rank": i + 1,
                        "added_group": m.get("added_group"),
                        "smiles": m.get("smiles"),
                        "estimated_binding_pct": m.get("estimated_binding_pct"),
                        "delta_binding_pct": m.get("delta_binding_pct"),
                        "validity_score": m.get("validity_score"),
                        "stability_tier": m.get("stability_tier"),
                        "qed": m.get("qed"),
                        "logp": m.get("logp"),
                        "mw": m.get("mw"),
                        "interaction_detail": m.get("interaction_detail"),
                    }
                    for i, m in enumerate(top_list)
                ],
            }

            md_lines = [
                f"# BioDock Jury Brief — {judge_summary['target_protein']} ({judge_summary['pdb_id']})",
                f"- **Baseline:** {judge_summary['baseline_compound']} | Est. Binding: {judge_summary['baseline_estimated_binding_pct']}%",
                f"- **Atom Index:** #{judge_summary['target_atom_idx']} | **Command:** {judge_summary['command']}",
                f"- **Scope:** {judge_summary['disclaimer']}",
                "",
                "## Top 10 Modifications",
            ]
            for row in judge_summary["top_10_modifications"]:
                md_lines.append(
                    f"{row['rank']}. **{row['added_group']}** — Binding: {row['estimated_binding_pct']}% "
                    f"(Δ {row['delta_binding_pct']:+}%) | Validity/Stability: {row['validity_score']}/100 ({row['stability_tier']}) | "
                    f"QED: {row['qed']} | {row['interaction_detail']}"
                )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "📥 تحميل تقرير اللجنة (JSON)",
                data=json.dumps(judge_summary, ensure_ascii=False, indent=2),
                file_name="biodock_jury_report.json",
                mime="application/json",
                width="stretch",
            )
            dl2.download_button(
                "📄 تحميل ملخص اللجنة (Markdown)",
                data="\n".join(md_lines),
                file_name="biodock_jury_brief.md",
                mime="text/markdown",
                width="stretch",
            )

            if top_list:
                pick_names = [
                    f"#{i+1} | {m.get('added_group')} — Binding: {m.get('estimated_binding_pct')}% (Δ {m.get('delta_binding_pct'):+}%)"
                    for i, m in enumerate(top_list)
                ]
                chosen_top_label = st.selectbox(
                    "اختر مركباً من أقوى 10 لعرض رسمته ثلاثية الأبعاد وتفصيل تفاعله الكامل:",
                    pick_names,
                    key="pick_top_mod_3d",
                )
                chosen_top_idx = pick_names.index(chosen_top_label)
                chosen_mod = top_list[chosen_top_idx]

                mc_left, mc_right = st.columns([1.6, 1.4])
                with mc_left:
                    st.markdown(f"**🧊 مجسم 3D منفصل: {chosen_mod.get('added_group')}**")
                    mod_payload = build_complex_3d_payload(
                        pdb_id=selected_pdb_sim,
                        sdf_block=chosen_mod.get("sdf_3d", ""),
                        highlight_residues=p_data.get("highlight_residues", []),
                        bond_types=all_bonds,
                        compound_data=chosen_mod,
                    )
                    render_3d_docking_complex_pro(
                        payload=mod_payload,
                        protein_data=p_data,
                        protein_style="Chemistry + Cartoon + Surface",
                        ligand_style="CPK Sticks & Spheres",
                        show_pocket_cage=True,
                        show_labels=True,
                        show_whole_enzyme_sites=False,
                        show_reactive_heads=True,
                        show_residue_spheres=True,
                        active_bond_types=active_bonds,
                        focused_residue=None,
                        height=440,
                        viewer_id=f"dock_viewer_mod_{chosen_top_idx}",
                    )
                with mc_right:
                    st.markdown("**🔬 تفصيل التفاعل والمقارنة مع الأصلي**")
                    if chosen_mod.get("img_2d"):
                        st.image(f"data:image/png;base64,{chosen_mod['img_2d']}", width="stretch")
                    st.markdown(f"- **SMILES الجديد:** `{chosen_mod.get('smiles')}`")
                    st.markdown(f"- **نسبة الارتباط التقديرية:** `{chosen_mod.get('estimated_binding_pct')}%` (الفرق عن الأصلي: `{chosen_mod.get('delta_binding_pct'):+}%`)")
                    st.markdown(f"- **التفاعل الناتج:** {chosen_mod.get('interaction_detail')}")
                    st.markdown("**رؤوس التفاعل المحسوبة لهذا المركب:**")
                    st.dataframe(mod_payload.get("reactive_heads", []), width="stretch")
    else:
        st.info("ميزة التعديل الذري متاحة للمركبات الكيميائية ذات صيغة SMILES (مثل Celecoxib أو Ibuprofen).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Autonomous Tool Calls / استدعاءات الأدوات", len(trace))
    m2.metric("Reasoning Stages / مراحل التفكير الذاتي", len(reasoning_log))
    m3.metric("Total Candidates Tested / إجمالي البدائل المختبرة", len(candidates))
    if detected_mod == "small_molecule" and c_data.get("valid"):
        m4.metric("Baseline QED | Score", f"{c_data.get('qed', '-')} | {c_data.get('optimization_score', '-')}")
    elif detected_mod == "engineered_tcell":
        m4.metric("Modality / النمط العلاجي", "CAR-T / Engineered T-Cell")
    elif detected_mod == "biologic_peptide" and c_data.get("valid"):
        m4.metric("Approx. MW (kDa) / الوزن التقريبي", c_data.get("approx_mw_kda", "N/A"))
    else:
        m4.metric("Mapped Target Sites", len(p_data.get("binding_sites_structured", [])))

    tabs = st.tabs([
        "🧠 Agent Reasoning & Evolution / رحلة تفكير الوكيل وتطور الأجيال",
        "🎯 Overview & Optimal Design / الملخص والتصميم الأفضل",
        "🧬 Target Sites, Bonds & Mechanism / مواقع الهدف والروابط وآلية التفاعل",
        "🔬 Construct / 3D Visuals & Body Journey / البنية والتصور البصري ومسار الجسم",
        "🛡️ Safety, Side Effects & Populations / الأمان والآثار الجانبية والفئات",
    ])

    with tabs[0]:
        st.subheader("Autonomous Multi-Round Reasoning Timeline / سجل تفكير الوكيل والنقد الذاتي بين الجولات")
        if reasoning_log:
            for step in reasoning_log:
                with st.container(border=True):
                    st.markdown(f"### 🔄 Step {step.get('step_number')}: `{step.get('stage')}`")
                    col_r1, col_r2 = st.columns(2)
                    with col_r1:
                        st.markdown("**🇸🇦 التحليل والفرضية / النقد الذاتي:**")
                        st.markdown(step.get("thought_ar", ""))
                        st.info(f"**الخطوة التالية للوكيل:** {step.get('next_action_ar', '')}")
                    with col_r2:
                        st.markdown("**🇬🇧 Hypothesis / Self-Critique:**")
                        st.markdown(step.get("thought_en", ""))
                        st.info(f"**Next Autonomous Action:** {step.get('next_action_en', '')}")
        else:
            st.info("Reasoning stages logged inside tool trace below.")

        st.divider()
        if detected_mod == "engineered_tcell":
            st.subheader("Generation 1 vs. Generation 2 CAR-T Variants / تطور تصاميم الخلايا التائية بين الجيل الأول والثاني")
            if candidates:
                var_rows = [
                    {
                        "Generation / الجيل": v.get("role", "-"),
                        "Variant Name / اسم التصميم": v.get("name", "-"),
                        "Balance Score / المؤشر": v.get("balance_score", "-"),
                        "scFv Affinity / ألفة التعرف": v.get("scfv_affinity", "-"),
                        "Hinge & TM / المنطقة المفصلية": v.get("hinge_tm", "-"),
                        "Co-stimulatory / التنشيط المشترك": v.get("costimulatory", "-"),
                        "Safety Switch / مفتاح الأمان": v.get("safety_switch", "-"),
                        "Rationale (AR)": v.get("rationale_ar", "-"),
                        "Rationale (EN)": v.get("rationale_en", "-"),
                    }
                    for v in candidates
                ]
                st.dataframe(var_rows, width="stretch")
        else:
            st.subheader("Baseline vs. Generation 1 vs. Generation 2 Analogs (RDKit) / مقارنة الأجيال بالأرقام")
            if candidates:
                table_rows = []
                valid_named = {}
                for idx, item in enumerate(candidates):
                    cname = item.get("name", f"Candidate_{idx+1}")
                    unique_key = f"{idx+1}. [{item.get('role', '')}] {cname}"
                    if item.get("valid") and item.get("img_2d"):
                        valid_named[unique_key] = item
                    table_rows.append({
                        "Stage / المرحلة": item.get("role", "-"),
                        "Name / الاسم": cname,
                        "Valid / صالح": item.get("valid"),
                        "Score / المؤشر": item.get("optimization_score", "-"),
                        "MW": item.get("mw", "-"),
                        "LogP": item.get("logp", "-"),
                        "TPSA": item.get("tpsa", "-"),
                        "HBD": item.get("hbd", "-"),
                        "HBA": item.get("hba", "-"),
                        "QED": item.get("qed", "-"),
                        "Lipinski Viol.": item.get("lipinski_violations", "-"),
                        "PAINS": ", ".join(item.get("pains", [])) if isinstance(item.get("pains"), list) else "-",
                        "SMILES": item.get("smiles", ""),
                    })
                st.dataframe(table_rows, width="stretch")

                if valid_named:
                    picked_key = st.selectbox("Inspect 2D structure / معاينة بنية مركب أو بديل", list(valid_named.keys()))
                    picked = valid_named[picked_key]
                    c_left, c_right = st.columns([1, 2])
                    with c_left:
                        st.image(f"data:image/png;base64,{picked['img_2d']}", caption=picked.get("name", ""), width="stretch")
                    with c_right:
                        st.markdown(f"**Stage / المرحلة:** `{picked.get('role', '-')}`")
                        st.markdown(f"**SMILES:** `{picked.get('smiles', '')}`")
                        st.markdown(f"**Score / المؤشر:** `{picked.get('optimization_score', '-')}` | **QED:** `{picked.get('qed', '-')}`")
                        st.markdown(f"**Rationale (AR):** {picked.get('rationale_ar', '-')}")
                        st.markdown(f"**Rationale (EN):** {picked.get('rationale_en', '-')}")

        with st.expander("Raw Autonomous Tool-Calling Trace / السجل التقني لاستدعاء الأدوات"):
            st.json(trace)

    with tabs[1]:
        st.subheader("Executive Summary / الملخص التنفيذي")
        render_bilingual_block(report.get("executive_summary", {}), lang_mode)
        st.divider()
        st.subheader("Optimal Candidate / Construct Selection / اختيار التصميم أو المرشح الأكثر توازناً")
        render_bilingual_block(report.get("optimal_candidate_selection", {}), lang_mode)

    with tabs[2]:
        st.subheader("Specific Target Sites, Bond Classification & Mechanism / المواقع المحددة وتصنيف الروابط وآلية الارتباط")
        render_bilingual_block(report.get("binding_sites_and_bonds", {}), lang_mode)

        sites_list = p_data.get("binding_sites_structured", [])
        if sites_list:
            st.markdown("#### Mapped Target Sites & Classified Bond Types / جدول المواقع المستخرجة وأنواع الروابط")
            site_rows = [
                {
                    "Site Type / النوع": s.get("site_type"),
                    "Position / الموقع": s.get("position"),
                    "Description / الوصف": s.get("description"),
                    "Residues / البقايا": s.get("residues_snippet"),
                    "Bond Types / أنواع الروابط": " | ".join(s.get("bond_types", [])),
                }
                for s in sites_list
            ]
            st.dataframe(site_rows, width="stretch")

        pdb_struct = p_data.get("pdb_structure_analysis", {})
        if pdb_struct.get("parsed") and pdb_struct.get("pocket_residues"):
            st.markdown(f"#### Parsed PDB Residue Chemistry ({pdb_struct.get('pdb_id')}) / تحليل كيمياء بقايا PDB")
            st.caption(
                f"Total residues parsed: {pdb_struct.get('residues_count')} | "
                f"Chains: {', '.join(pdb_struct.get('chains', []))}"
            )
            st.dataframe(pdb_struct.get("pocket_residues", []), width="stretch")

        st.divider()
        st.subheader("Strengths & Weaknesses / نقاط القوة والضعف")
        render_bilingual_block(report.get("strengths_and_weaknesses", {}), lang_mode)

    with tabs[3]:
        st.subheader("In Vivo Journey (LADME / Cellular Trafficking) / مسار المركب أو الخلايا داخل الجسم")
        render_bilingual_block(report.get("ladme_journey", {}), lang_mode)
        st.divider()

        pdb_list = p_data.get("pdb_ids", [])
        all_highlight_res = p_data.get("highlight_residues", [])
        sites_list = p_data.get("binding_sites_structured", [])

        site_options = {"All Annotated Binding/Extracellular Sites (كل المواقع المحددة)": all_highlight_res}
        for idx, s in enumerate(sites_list):
            if s.get("residue_numbers"):
                label = f"{idx+1}. [{s.get('site_type')}] Pos {s.get('position')} — {s.get('description', '')[:45]}"
                site_options[label] = s.get("residue_numbers")

        if detected_mod == "engineered_tcell":
            col_arch, col_pdb = st.columns([1.2, 1])
            with col_arch:
                st.markdown("### 🧬 Engineered T-Cell Construct Architecture / البنية الهندسية للمستقبل الخلوي")
                st.markdown(f"- **Receptor Class / نوع المستقبل:** {c_data.get('receptor_type')}")
                st.markdown(f"- **Generation / الجيل:** {c_data.get('generation')}")
                st.markdown(f"- **Extracellular Domain / النطاق الخارجي:** {c_data.get('extracellular_domain')}")
                st.markdown(f"- **Hinge & Transmembrane / المنطقة المفصلية والغشائية:** {c_data.get('hinge_transmembrane')}")
                st.markdown(f"- **Co-stimulatory Domains / نطاقات التنشيط المشترك:** {', '.join(c_data.get('costimulatory_domains', []))}")
                st.markdown(f"- **Intracellular Signaling / الإشارة الداخلية:** {c_data.get('signaling_domain')}")
                st.markdown(f"- **Recognition Mode / آلية التعرف:** {c_data.get('mhc_dependency')}")
            with col_pdb:
                selected_pdb = st.selectbox(
                    "Target Antigen PDB ID / معرف تركيب المستضد",
                    pdb_list if pdb_list else ["None"],
                )
                selected_site_label = st.selectbox(
                    "Focus Target Epitope / Domain / تركيز على نطاق المستضد",
                    list(site_options.keys()),
                )
                highlight_toggle = st.checkbox(
                    "Highlight Target Domain Residues / إبراز بقايا الموقع",
                    value=True,
                )
                active_res_focus = site_options.get(selected_site_label, all_highlight_res)
                st.markdown("**3D Target Antigen / المستضد ثلاثي الأبعاد**")
                render_3d_pdb_with_sites(selected_pdb, active_res_focus, highlight_sites=highlight_toggle, height=270)
        else:
            v1, v2, v3 = st.columns(3)
            with v1:
                st.markdown("**2D Structure (RDKit) / البنية ثنائية الأبعاد**")
                if c_data.get("img_2d"):
                    st.image(f"data:image/png;base64,{c_data['img_2d']}", width="stretch")
                else:
                    st.info("2D image applies to valid chemical SMILES.")
            with v2:
                st.markdown("**3D Conformer (3Dmol.js) / المجسم ثلاثي الأبعاد**")
                render_3d_molecule(c_data.get("sdf_3d", ""), height=270)
            with v3:
                selected_pdb = st.selectbox(
                    "Target PDB ID / معرف تركيب البروتين",
                    pdb_list if pdb_list else ["None"],
                )
                selected_site_label = st.selectbox(
                    "Focus Binding Site / تركيز على موقع ارتباط",
                    list(site_options.keys()),
                )
                highlight_toggle = st.checkbox(
                    "Highlight Selected Site Residues / إبراز بقايا الموقع المحدد",
                    value=True,
                )
                active_res_focus = site_options.get(selected_site_label, all_highlight_res)
                st.markdown("**3D Target Protein / البروتين ثلاثي الأبعاد**")
                render_3d_pdb_with_sites(selected_pdb, active_res_focus, highlight_sites=highlight_toggle, height=250)

        with st.expander("Computed Entity / Construct Profile / البيانات المحسوبة التفصيلية"):
            st.json({k: v for k, v in c_data.items() if k not in {"sdf_3d", "img_2d"}})

    with tabs[4]:
        st.subheader("Off-Targets & Adverse Events (CRS / ICANS / Side Effects) / الآثار الجانبية والمخاطر المناعية")
        render_bilingual_block(report.get("off_targets_and_side_effects", {}), lang_mode)
        st.divider()
        st.subheader("Pregnancy, Chronic Conditions & Sensitive Populations / أمان الحوامل والأمراض المزمنة")
        render_bilingual_block(report.get("special_populations_safety", {}), lang_mode)
        with st.expander("PubMed Literature Evidence / الأدلة المنشورة في PubMed"):
            st.text(out.get("pubmed_text", ""))
else:
    st.info(
        "Configure the target protein and entity in the sidebar, then click **Run Autonomous Agent**. / "
        "حدّد الهدف البروتيني والمركب أو بناء CAR-T من الشريط الجانبي ثم اضغط **تشغيل الوكيل المستقل**."
    )
