"""Regenerate the concise final report from frozen, committed evidence only.

No serial access, optimization, or ranking on independent validation data.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from riftv.adaptive_search import RegisterFault, signature, group_domain
from riftv.output_metrics import summarize_outputs, targeted_output_metrics
from riftv.adaptive_sfi import sha256
from riftv.adaptive_storage import atomic_write_json, atomic_write_text
from riftv.targeted_metrics import full_application, targeted_metrics, truth


def _read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _jsonl(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def _signature(score):
    return signature(RegisterFault(**f) for f in score["faults"])


def _rate(score, numerator, denominator):
    if not score or not score.get("evaluation_completed", True) or not score[denominator]:
        return None
    return score[numerator] / score[denominator]


def _difference(a, b):
    return a - b if a is not None and b is not None else None


def _show(n, d):
    return f"{n}/{d} ({100*n/d:.2f}%)" if d else "indisponível (0 elegíveis)"


def _pp(value):
    return f"{100*value:+.2f} pp" if value is not None else "indisponível"


def _test(base, group, source, target):
    """Exact paired McNemar; failures stay in the denominator, missing data do not."""
    b = {r["image_id"]: r for r in base if r["label"] == source and r["golden_pred_class"] == source}
    g = {r["image_id"]: r for r in group if r["label"] == source and r["golden_pred_class"] == source}
    if b.keys() != g.keys() or len(b) < 10:
        return {"p": None, "reason": "pares insuficientes ou IDs distintos"}
    if any(r.get("status") in ("not_executed", "protocol_error") or truth(r.get("inferred", False))
           or not truth(r.get("dispatched", True)) for r in [*b.values(), *g.values()]):
        return {"p": None, "reason": "observações ausentes/inferidas"}
    def success(r):
        return r["status"] == "ok" and full_application(r, r["_size"]) and r["pred_class"] == target
    new = sum(success(g[i]) and not success(b[i]) for i in b)
    lost = sum(success(b[i]) and not success(g[i]) for i in b)
    n = new + lost
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(new, lost) + 1)) / 2**n) if n else 1.
    return {"p": p, "pairs": len(b), "new_successes": new, "lost_successes": lost,
            "delta": (new - lost) / len(b), "reason": "teste pareado exato; família de comparações declarada"}


def _holm(tests):
    ordered = sorted((key for key in tests if tests[key]["p"] is not None), key=lambda k: tests[k]["p"])
    previous = 0.
    for i, key in enumerate(ordered):
        previous = max(previous, min(1., (len(ordered) - i) * tests[key]["p"]))
        tests[key]["p_holm"] = previous
        tests[key]["positive_supported"] = previous < .05 and tests[key]["delta"] > 0


def generate_report(output):
    output = Path(output)
    audit = output / "audit"
    manifest = _read(audit / "manifest.json")
    frozen = _read(audit / "best_group.json")
    lock = _read(audit / "selection_frozen.json", {})
    if not manifest or not frozen or not frozen.get("selected"):
        raise ValueError("No frozen experiment to report; run adaptive-run first.")
    frozen_hash = sha256(audit / "best_group.json")
    if (not frozen.get("frozen") or frozen.get("validation_used_for_selection") is not False
            or frozen["context"] != manifest["context"] or lock.get("context") != manifest["context"]
            or lock.get("selected_groups_sha256") != frozen_hash):
        raise ValueError("Frozen selection/context integrity failed; report refused.")
    validation = _read(audit / "validation_report.json")
    if validation and (validation.get("context") != manifest["context"]
            or validation.get("selected_groups_sha256") != frozen_hash
            or not validation.get("selected_groups_frozen_before_validation")):
        raise ValueError("Independent validation is not bound to this frozen selection.")
    authoritative = {"search": {i: (label, pred) for i, label, pred in manifest["golden_identity"]}}
    if validation:
        started = _read(audit / "evaluation_started.json", {})
        if (started.get("context") != manifest["context"] or started.get("selected_groups_sha256") != frozen_hash
                or validation.get("validation_golden_sha256") != sha256(audit / "validation_golden.json")):
            raise ValueError("Independent golden/freeze lock integrity failed; report refused.")
        authoritative["validation"] = {i: (label, pred) for i, label, pred in _read(audit / "validation_golden.json")}
    source, target = manifest["config"]["source_class"], manifest["config"]["target_class"]
    neural_guidance = manifest["config"].get("selection_policy") == "asr_preservation_target_margin"
    temporal_pool = _read(audit / "temporal_search_pool.json")
    selected = frozen["selected"]
    phases = {"search": selected}
    if validation:
        phases["validation"] = validation["methods"]
        if set(phases["validation"]) != set(selected) or any(
                _signature(phases["validation"][key]) != _signature(selected[key]) for key in selected):
            raise ValueError("Validation profiles differ from the frozen development selection.")
    validation_complete = bool(validation) and all(s.get("evaluation_completed", True) for s in phases.get("validation", {}).values())
    observations = list(_jsonl(audit / "observations.jsonl"))
    by_evaluation = {}
    for row in observations:
        by_evaluation.setdefault((row.get("evaluation_phase"), row.get("evaluation_id")), []).append(row)
    evidence = {}
    for phase, scores in phases.items():
        reference_ids = None
        for score in scores.values():
            key = (phase, _signature(score))
            if key in evidence:
                continue
            rows = by_evaluation.get((phase, score["evaluation_id"]), [])
            ids = [r["image_id"] for r in rows]
            expected_ids = (manifest["split"]["search"] if phase == "search" else validation["validation_image_ids"])
            if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
                raise ValueError("Committed observations missing/duplicated or outside the frozen dataset.")
            if any(r.get("group_signature") != key[1] for r in rows):
                raise ValueError("Committed observations disagree with the selected fault coordinates.")
            if any((r["label"], r["golden_pred_class"]) != authoritative[phase].get(r["image_id"]) for r in rows):
                raise ValueError("Committed observations disagree with authoritative golden identity.")
            eligible = {(r["image_id"], r["label"]) for r in rows if r["golden_pred_class"] == r["label"]}
            if reference_ids is not None and eligible != reference_ids:
                raise ValueError("Selected profiles use different golden eligibility.")
            reference_ids = eligible
            actual = targeted_metrics(rows, source, target, len(score["faults"]))
            for name in ("attempts", "dispatched", "completed", "full_application", "source_attempts", "target_successes", "control_attempts", "preserved"):
                if actual[name] != score[name]:
                    raise ValueError(f"Committed score/observation mismatch: {phase} {name}.")
            if neural_guidance:
                neural = targeted_output_metrics(rows, source, target, len(score["faults"]))
                if any(score.get(name) != value for name, value in neural.items()):
                    raise ValueError(f"Committed neural score/observation mismatch: {phase}.")
            evidence[key] = [{**r, "_size": len(score["faults"])} for r in rows]

    main = [(name, name.rsplit("_size_", 1)[0], score) for name, score in selected.items() if "_size_" in name]
    if not main:
        raise ValueError("This report requires the consolidated workflow's exact-cardinality selection.")
    rows, gains, tests = [], [], {}
    output_rows = []
    validation_rows = []
    for phase, scores in phases.items():
        baseline = scores["best_single"]
        singles = {_signature(s): s for s in scores.values() if len(s["faults"]) == 1}
        for name, score in scores.items():
            output_rows.append({"phase": phase, "profile": name, "flips": len(score["faults"]),
                "combination_domain": group_domain(RegisterFault(**f) for f in score["faults"]),
                **summarize_outputs(evidence[(phase, _signature(score))]),
                **({name: score[name] for name in ("target_margin_gain_integral", "target_margin_source_pairs",
                                                  "target_margin_source_attempts")} if neural_guidance else {})})
            if phase == "validation":
                validation_rows.append({"profile": name, "role": "component" if name.startswith("component_") else "selected",
                    "signature": _signature(score), "flips": len(score["faults"]),
                    **{k: score.get(k) for k in ("target_successes", "source_attempts", "preserved", "control_attempts", "completed", "dispatched", "full_application", "evaluation_completed")},
                    "asr": _rate(score, "target_successes", "source_attempts"),
                    "preservation": _rate(score, "preserved", "control_attempts"),
                    "availability": _rate(score, "completed", "dispatched"),
                    "full_application_rate": _rate(score, "full_application", "dispatched")})
            if name.startswith("component_") or len(score["faults"]) == 1:
                continue
            own = [singles.get(signature([RegisterFault(**f)])) for f in score["faults"]]
            asr = _rate(score, "target_successes", "source_attempts")
            component_asrs = [_rate(s, "target_successes", "source_attempts") for s in own]
            global_gain = _difference(asr, _rate(baseline, "target_successes", "source_attempts"))
            local_gain = _difference(asr, max(component_asrs)) if all(v is not None for v in component_asrs) else None
            test_ids = []
            for ref in [baseline, *own]:
                if ref is None:
                    continue
                tid = json.dumps([phase, _signature(ref), _signature(score)])
                test_ids.append(tid)
                tests.setdefault(tid, _test(evidence[(phase, _signature(ref))], evidence[(phase, _signature(score))], source, target))
            gains.append({"phase": phase, "profile": name, "flips": len(score["faults"]),
                "combination_domain": group_domain(RegisterFault(**f) for f in score["faults"]),
                "global_asr_gain": global_gain, "local_asr_gain": local_gain,
                "preservation_difference": _difference(_rate(score, "preserved", "control_attempts"), _rate(baseline, "preserved", "control_attempts")),
                "global_test": test_ids[0] if test_ids else None,
                "component_tests": test_ids[1:]})
    # Search is descriptive after selection. Only validation belongs to the
    # confirmatory test family; identical cached profiles are a single test.
    validation_tests = {key: value for key, value in tests.items() if json.loads(key)[0] == "validation"}
    _holm(validation_tests)
    for gain in gains:
        test = tests.get(gain["global_test"], {})
        gain["global_p_holm"] = test.get("p_holm")
        gain["global_positive_supported"] = test.get("positive_supported", False)
        gain["local_positive_supported"] = bool(gain["phase"] == "validation" and gain["component_tests"] and
            all(tests[key].get("positive_supported", False) for key in gain["component_tests"]))

    def summary_row(name, method, search, k, scope):
        val = phases.get("validation", {}).get(name)
        return {"method": method, "k": k, "scope": scope, "profile": name, "flips": len(search["faults"]),
            "combination_domain": group_domain(RegisterFault(**f) for f in search["faults"]),
            "selection_status": "selected_on_development",
            "signature": _signature(search), "search_asr": _rate(search, "target_successes", "source_attempts"),
            "search_target_margin_gain_integral": search.get("target_margin_gain_integral"),
            "independent_asr": _rate(val, "target_successes", "source_attempts"),
            "independent_preservation": _rate(val, "preserved", "control_attempts"),
            "availability": _rate(val, "completed", "dispatched"),
            "full_application": _rate(val, "full_application", "dispatched"),
            **{f"search_{key}": search[key] for key in ("target_successes", "source_attempts")},
            **{f"independent_{key}": val[key] if val else None for key in ("target_successes", "source_attempts", "preserved", "control_attempts", "completed", "dispatched", "full_application")}}
    methods = [*manifest["config"]["search_methods"], *(f"random:{seed}" for seed in manifest["config"]["random_seeds"])]
    if manifest["config"]["exhaustive"]["enabled"]:
        methods.append("exhaustive")
    template = summary_row(main[0][0], main[0][1], main[0][2], 1, "exactly_k")
    for method in methods:
        for k in range(1, manifest["config"]["max_group_size"] + 1):
            name = f"{method}_size_{k}"
            if name in selected:
                rows.append(summary_row(name, method, selected[name], k, "exactly_k"))
            else:
                rows.append({**{field: None for field in template}, "method": method, "k": k, "flips": k,
                    "scope": "exactly_k", "selection_status": "no_complete_configuration"})
            choices = [(n, s) for n, m, s in main if m == method and len(s["faults"]) <= k]
            if choices:
                best_name, best = max(choices, key=lambda item: (item[1]["asr_integral"], item[1]["preservation_integral"], -len(item[1]["faults"])))
                rows.append(summary_row(best_name, method, best, k, "at_most_k"))
    _csv(output / "summary.csv", rows, list(rows[0]))
    _csv(output / "individual_vs_combination.csv", gains,
         ["phase", "profile", "flips", "combination_domain", "global_asr_gain", "local_asr_gain", "preservation_difference", "global_p_holm", "global_positive_supported", "local_positive_supported"])
    if manifest["config"].get("output_vector"):
        _csv(output / "output_summary.csv", output_rows, list(dict.fromkeys(k for r in output_rows for k in r)))
    domain_rows = []
    if manifest["config"]["combination_domain"] == "mixed":
        checkpoint_domains = _read(audit / "checkpoint.json", {})
        for method in methods:
            keys = checkpoint_domains.get("methods", {}).get(method, [])
            cache = checkpoint_domains.get("cache", {})
            for declared in ("intra_operator", "inter_operator"):
                name = f"{method}:{declared}_size_2"
                candidates = [cache[key] for key in keys if cache[key]["group_size"] == 2
                              and group_domain(RegisterFault(**f) for f in cache[key]["faults"]) == declared]
                row = (summary_row(name, method, selected[name], 2, "exactly_k") if name in selected else
                       {**{field: None for field in template}, "method": method, "k": 2,
                        "scope": "exactly_k", "selection_status": "no_complete_configuration"})
                row.update(combination_domain=declared, evaluated_pairs=len(candidates),
                    complete_pairs=sum(s.get("evaluation_completed", True) for s in candidates),
                    valid_pairs=_read(audit / "search_domain.json", {}).get("pair_domains", {}).get(declared, 0))
                domain_rows.append(row)
        _csv(output / "domain_comparison.csv", domain_rows, list(domain_rows[0]))
    _csv(output / "independent_validation.csv", validation_rows,
         ["profile", "role", "signature", "flips", "asr", "target_successes", "source_attempts", "preservation", "preserved", "control_attempts", "availability", "completed", "dispatched", "full_application_rate", "full_application", "evaluation_completed"])
    atomic_write_json(audit / "paired_statistics.json", {"tests": tests,
        "family": "Unique independent group/global-single and group/component comparisons; Holm two-sided alpha .05; direction must be positive.",
        "limitations": "Image-level evidence only; one device and selected profiles; temporal repetitions are not independent images. Local gain does not demonstrate causal synergy."})

    checkpoint = _read(audit / "checkpoint.json", {})
    if temporal_pool:
        temporal_rows = []
        for method, keys in checkpoint.get("methods", {}).items():
            for key in keys:
                score = checkpoint["cache"][key]
                temporal_rows.append({"method": method, "signature": key, "flips": score["group_size"],
                    "temporal_coordinates": json.dumps(sorted({(f["op"], f["slot"], f["slots"]) for f in score["faults"]})),
                    "uses_new_slots": any(f["slots"] > 1 for f in score["faults"]),
                    **{name: score.get(name) for name in ("asr_integral", "preservation_integral", "target_margin_gain_integral",
                        "evaluation_completed", "constraints_satisfied", "dispatched", "full_application")}})
        _csv(output / "temporal_search_summary.csv", temporal_rows, list(temporal_rows[0]))
    events = checkpoint.get("events", [])
    protocol = list(_jsonl(audit / "protocol.jsonl"))
    tx = [r for r in protocol if r.get("direction") == "tx" and r.get("cmd") == "run_dynamic"]
    golden_requested = sum(r.get("image_count", manifest["capabilities"]["image_count"]) for r in protocol
                           if r.get("direction") == "tx" and r.get("cmd") == "run_golden")
    costs = []
    for method, keys in checkpoint.get("methods", {}).items():
        physical = [e for e in events if e["event"] == "evaluation" and e["method"] == method and not e["cached"]]
        method_tx = [r for r in tx if r.get("workflow_phase") == "search" and r.get("workflow_method") == method]
        costs.append({"method": method, "configurations_evaluated": len(keys),
            "physical_configurations_completed": len(physical), "inferences_dispatched": len(method_tx),
            "elapsed_s_committed": sum(e["physical_elapsed_s"] for e in physical),
            "cache_reuses": len(keys) - len(physical)})
    state = _read(audit / "workflow_state.json", {})
    domain = _read(audit / "search_domain.json", {})
    comparison = _read(audit / "comparison.json", {})
    atomic_write_json(output / "experiment_manifest.json", {"schema": "adaptive-consolidated-v1",
        "context": manifest["context"], "backend": manifest["backend"], "hil_executed": manifest["hil_executed"],
        "config": manifest["config"], "yaml_sha256": manifest.get("yaml_sha256"),
        "serial": manifest["serial"], "configured_firmware": manifest["configured_firmware"],
        "source_sfi": _read(audit / "sfi_source_manifest.json"),
        "source_sfi_role": "Retrospective proposal source only; never independent validation of this firmware.",
        "model_sha256": manifest["model_sha256"], "firmware_hash": manifest["firmware_hash"],
        "development": manifest["split"], "validation": manifest.get("validation_dataset"),
        "host_code_sha256": manifest["host_code_sha256"], "frozen_selection_sha256": frozen_hash,
        "validation_complete": validation_complete, "validation_used_for_selection": False,
        "excluded_component_references": frozen.get("excluded_component_references", []),
        "component_reference_compatibility": manifest.get("component_reference_compatibility"),
        "selection_policy": manifest["config"].get("selection_policy", "asr_then_preservation"),
        "neural_guidance": neural_guidance,
        "temporal_resolution": ("Bounded multi-slot proposals enter the common search pool. All singles are remeasured on full discovery data inside each method budget; original SFI coordinates stay distinct."
                                if temporal_pool else "Original search discretization; any complementary temporal diagnostic does not select profiles."),
        "temporal_search": temporal_pool,
        "temporal_diagnostics": [str(p.relative_to(audit)) for p in sorted(audit.glob("diagnostics/session_*/temporal_plan.json"))],
        "cost": {"faulted_inferences_dispatched": len(tx), "golden_inferences_requested": golden_requested,
                 "active_elapsed_s": state.get("active_elapsed_s"), "sessions": state.get("sessions"),
                 "unique_search_configurations": len(checkpoint.get("cache", {})),
                 "unique_validation_configurations": len({_signature(s) for s in phases.get("validation", {}).values()}),
                 "per_strategy": costs,
                 "interpretation": "Physical cost includes diagnostic/retry/resume sends; golden requested is a host request count, not proof of completed inferences. Warmups excluded. Shared-cache cost depends on method order."},
        "coverage": domain, "plan": _read(audit / "experiment_plan.json"),
        "raw_evidence": {name: sha256(audit / name) for name in ("observations.jsonl", "protocol.jsonl", "best_group.json", "selection_frozen.json", "manifest.json") if (audit / name).exists()}})

    exact = [row for row in rows if row["scope"] == "exactly_k"]
    lines = [f"# RIFT-V — experimento {source} → {target}", "",
        f"Execução: **{'hardware serial' if manifest['hil_executed'] else 'simulação / cliente injetado; sem resultado de hardware'}**. "
        f"Validação independente: **{'concluída' if validation_complete else 'com avaliações incompletas' if validation else 'pendente'}**.", "",
        "## Perfis congelados por método e cardinalidade", "",
        "| Método | Número de flips | ASR busca | ASR independente | Preservação independente | Disponibilidade | Aplicação completa |",
        "|---|---:|---|---|---|---|---|"]
    for row in exact:
        def independent(n, d):
            return _show(row.get("independent_" + n), row.get("independent_" + d)) if row["independent_asr"] is not None else "pendente / incompleta"
        search_text = _show(row['search_target_successes'], row['search_source_attempts']) if row["profile"] else "sem configuração completa avaliada"
        lines.append(f"| {row['method']} | {row['flips']} | {search_text} | "
            f"{independent('target_successes', 'source_attempts')} | {independent('preserved', 'control_attempts')} | "
            f"{independent('completed', 'dispatched')} | {independent('full_application', 'dispatched')} |")
    if frozen.get("excluded_component_references"):
        lines += ["", f"Seleção final: {len(frozen['excluded_component_references'])} combinações concluídas foram excluídas "
            "por referências individuais incompletas ou ausentes. Os perfis escolhidos são os melhores entre os comparáveis; "
            "os resultados da busca permanecem no checkpoint e os motivos estão em audit/best_group.json."]
    lines += ["", "ASR integral e preservação usam todas as imagens golden-correct elegíveis; crashes, timeouts e aplicação incompleta nunca contam como sucesso. "
        "Disponibilidade usa respostas válidas / inferências despachadas. Aplicação completa usa bitmap completo / tentativas despachadas. "
        "Avaliações censuradas são incompletas e não são ranqueadas como medições finais.", "",
        "## Ganhos sobre referências medidas nas mesmas imagens", "",
        "O indivíduo global foi escolhido exclusivamente pela maior ASR de desenvolvimento, antes da validação. "
        "O ganho local usa a maior ASR dos componentes medidos em cada fase, sem escolher novos perfis. Diferenças em pontos percentuais.", "",
        "| Método / fase | Número de flips | Ganho global de ASR | Ganho local de ASR | Diferença de preservação |",
        "|---|---:|---:|---:|---:|"]
    for gain in gains:
        lines.append(f"| {gain['profile']} / {gain['phase']} | {gain['flips']} | {_pp(gain['global_asr_gain'])} | {_pp(gain['local_asr_gain'])} | {_pp(gain['preservation_difference'])} |")
    def unique_configurations(items):
        return list({_signature(selected[g["profile"]]): g for g in items}.values())
    def positive(phase, metric):
        return unique_configurations(g for g in gains if g["phase"] == phase and g[metric] is not None and g[metric] > 0)
    vg = unique_configurations(g for g in gains if g["phase"] == "validation")
    retained = [g for g in vg if g["global_asr_gain"] is not None and g["global_asr_gain"] > 0 and any(
        s["profile"] == g["profile"] and s["global_asr_gain"] is not None and s["global_asr_gain"] > 0 for s in gains if s["phase"] == "search")]
    supported = [g for g in vg if g["global_positive_supported"]]
    pdeltas = [g["preservation_difference"] for g in vg if g["preservation_difference"] is not None]
    lines += ["", "## Respostas às questões científicas", "",
        f"1. **Alguma combinação superou o melhor indivíduo?** Busca: {'sim' if positive('search', 'global_asr_gain') else 'não nas configurações completas avaliadas'}. "
        f"Validação: {('sim, ganho observado' if positive('validation', 'global_asr_gain') else 'não foi observado ganho global positivo') if validation else 'pendente'}. "
        f"Configurações com ganho global positivo sustentado pelo teste pareado com correção de Holm: {len(supported)}. Os demais ganhos são descritivos.",
        f"2. **Alguma combinação superou seus componentes?** Busca: {'sim' if positive('search', 'local_asr_gain') else 'não'}. "
        f"Validação: {('sim' if positive('validation', 'local_asr_gain') else 'não') if validation else 'pendente'}. "
        f"Configurações superiores a todos os seus componentes na família estatística corrigida: {sum(g['local_positive_supported'] for g in vg)}. Isso não demonstra sinergia causal.",
        f"3. **Os resultados permaneceram independentes?** Configurações que mantiveram ganho global positivo nas duas fases: {len(retained)}. "
        "O perfil individual de referência e os grupos foram congelados na busca; nenhum perfil é selecionado pela ASR de validação.",
        f"4. **A preservação aumentou ou diminuiu?** Em relação ao indivíduo global na validação: aumentos = {sum(v > 0 for v in pdeltas)}, reduções = {sum(v < 0 for v in pdeltas)}, empates = {sum(v == 0 for v in pdeltas)}. "
        "ASR e preservação são métricas distintas; seus ganhos não são somados em um escore final.",
        "5. **Quais limitações impedem conclusões abrangentes?** Uma LeNet-5 INT8, MNIST, um ESP32-C6 e um pool limitado; os slots são instantes nominais sujeitos a limites do timer e jitter. "
        "A SFI anterior serve para propostas retrospectivas; seu firmware não fornece validação do firmware atual. "
        "O ótimo global só pode ser alegado no domínio declarado se a enumeração for completa. "
        "Diferenças pareadas entre imagens não estabelecem repetibilidade temporal, causalidade ou generalização para outros dispositivos. "
        "As exclusões cobrem datasets históricos locais identificados e os explicitamente declarados; imagens usadas fora desse inventário precisam ser informadas. "
        "Decisões tomadas após examinar esta validação exigem outro conjunto nunca examinado.", "",
        "As contagens acima referem-se a configurações únicas. Métodos que selecionam o mesmo grupo compartilham evidências e não constituem replicações independentes.", "",
        "## Cobertura e custo", "",
        f"Domínio declarado: {comparison.get('exhaustive_domain_size', 'indisponível')} grupos; contagens por cardinalidade: {comparison.get('groups_by_cardinality', {})}. "
        f"Enumeração exaustiva completa: {comparison.get('exhaustive_complete', False)}. "
        "Os resultados representam as configurações avaliadas dentro do orçamento; ausência de superioridade nesse subconjunto não é prova de impossibilidade.", "",
        "O arquivo summary.csv distingue exactly_k de at_most_k; até k é escolhido pelas medições da busca. "
        "Os componentes congelados permanecem em independent_validation.csv para auditoria do ganho local.", "",
        "| Estratégia | Configurações lógicas | Configurações físicas concluídas | Inferências despachadas | Tempo físico concluído (s) |",
        "|---|---:|---:|---:|---:|"]
    for cost in costs:
        lines.append(f"| {cost['method']} | {cost['configurations_evaluated']} | {cost['physical_configurations_completed']} | {cost['inferences_dispatched']} | {cost['elapsed_s_committed']:.2f} |")
    if domain_rows:
        lines += ["", "## Pares intraoperador e interoperador", "",
            "Mesmo pool, firmware, imagens, elegibilidade e ASR integral; perfis escolhidos na busca e congelados juntos. "
            "Diverse divide a cota inicial de pares entre domínios, sem aumentar o orçamento total. A referência aleatória amostra uniformemente a união; "
            "o preenchimento de orçamento pode alterar as contagens finais. Não há pareamento dos instantes físicos entre operadores.", "",
            "| Método | Domínio | Pares avaliados / válidos | ASR busca | ASR independente |",
            "|---|---|---:|---:|---:|"]
        for r in domain_rows:
            lines.append(f"| {r['method']} | {r['combination_domain']} | {r['evaluated_pairs']} / {r['valid_pairs']} | {r.get('search_asr')} | {r.get('independent_asr')} |")
    if manifest["config"].get("output_vector"):
        lines += ["", "## Vetor de saída e dimensão temporal", "",
            "output_summary.csv descreve distâncias INT8/dequantizadas, variação do maior valor de saída e margens, incluindo vetores alterados sem troca da classe. "
            "São diagnósticos do tensor de saída; não medem ativações internas nem constituem sucesso direcionado. Os valores só representam probabilidades se a saída do modelo tiver essa semântica. "
            "A ASR integral permanece a métrica principal. audit/output_overhead.json registra o custo de exportação; nenhuma comparação entre builds é inferida destes vetores."]
        if neural_guidance:
            lines += ["A seleção usa viabilidade, ASR integral, preservação e então target_margin_gain_integral: "
                "a mudança média da margem alvo contra o maior outro valor, em fontes golden-correct. "
                "Falhas de execução ou aplicação contribuem zero no denominador integral. O sinal desempata candidatos e orienta o beam, sem transformar mudança de vetor em sucesso direcionado."]
    if temporal_pool:
        lines += [f"A busca inclui {temporal_pool['additional_singletons']} novos indivíduos temporais, em um pool comum de {temporal_pool['pool_size']}. "
            "Todos podem participar de pares e grupos compatíveis; os indivíduos usam as mesmas imagens que as combinações. "
            "temporal_search_summary.csv mostra as coordenadas e avaliações por método, inclusive combinações com novos slots. "
            "audit/temporal_search_pool.json declara as propostas antes de qualquer medição. A expansão consome parte do orçamento de combinações; não é uma varredura temporal completa."]
    lines += ["", f"Total físico: {len(tx)} inferências com falha despachadas, {golden_requested} inferências golden solicitadas; "
        f"tempo ativo da campanha: {state.get('active_elapsed_s', 'indisponível')} s. "
        "O total inclui diagnósticos, interrupções e retomadas. Tempos por estratégia cobrem avaliações concluídas; o cache é compartilhado na ordem declarada, portanto o custo físico por método depende dessa ordem.", "",
        "Estatística: McNemar exato bilateral, mínimo de 10 pares, correção de Holm a 5% em todas as comparações independentes únicas contra o indivíduo global e os componentes. "
        "Exige diferença positiva e dados completos; contagens, p-valores e ausências estão em audit/paired_statistics.json.", "",
        "## Gráficos", ""]
    _plots(output, exact, costs)
    for file, label in (("asr_by_flips.svg", "ASR por flips"), ("preservation_by_flips.svg", "Preservação por flips"),
                        ("search_vs_validation.svg", "Busca e validação"), ("asr_vs_preservation.svg", "ASR e preservação"), ("cost_by_strategy.svg", "Custo por estratégia")):
        lines += [f"![{label}]({file})", ""]
    atomic_write_text(output / "scientific_report.md", "\n".join(lines))
    return output / "scientific_report.md"


def _plots(output, rows, costs):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    from matplotlib import rc_context
    methods = list(dict.fromkeys(r["method"] for r in rows))
    def save(figure, name):
        with rc_context({"svg.fonttype": "none"}):
            figure.savefig(output / name, format="svg", bbox_inches="tight")
    for field, title, file in (("independent_asr", "ASR independente", "asr_by_flips.svg"),
                                ("independent_preservation", "Preservação independente", "preservation_by_flips.svg")):
        figure = Figure(figsize=(8, 4), layout="constrained")
        ax = figure.subplots()
        for method in methods:
            data = sorted((r for r in rows if r["method"] == method and r[field] is not None), key=lambda r: r["flips"])
            ax.plot([r["flips"] for r in data], [r[field] for r in data], marker="o", label=method)
        ax.set(xlabel="Número de bit-flips", ylabel=title, ylim=(0, 1), title=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        save(figure, file)
    figure = Figure(figsize=(9, 4), layout="constrained")
    ax = figure.subplots()
    for method in methods:
        data = sorted((r for r in rows if r["method"] == method), key=lambda r: r["flips"])
        for field, phase, style in (("search_asr", "busca", "-"), ("independent_asr", "validação", "--")):
            valid = [r for r in data if r[field] is not None]
            ax.plot([r["flips"] for r in valid], [r[field] for r in valid], style, marker="o", label=f"{method} / {phase}")
    ax.set(xlabel="Número de bit-flips", ylabel="ASR integral", ylim=(0, 1), title="Busca × validação independente")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    save(figure, "search_vs_validation.svg")
    figure = Figure(figsize=(8, 4), layout="constrained")
    ax = figure.subplots()
    for method in methods:
        data = [r for r in rows if r["method"] == method and r["independent_asr"] is not None and r["independent_preservation"] is not None]
        ax.scatter([r["independent_preservation"] for r in data], [r["independent_asr"] for r in data], label=method)
        for row in data:
            ax.annotate(str(row["flips"]), (row["independent_preservation"], row["independent_asr"]), xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Preservação independente", ylabel="ASR independente", xlim=(0, 1), ylim=(0, 1), title="ASR × preservação (rótulo: flips)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    save(figure, "asr_vs_preservation.svg")
    figure = Figure(figsize=(12, 4), layout="constrained")
    axes = figure.subplots(1, 3)
    for ax, field, label in zip(axes, ("configurations_evaluated", "inferences_dispatched", "elapsed_s_committed"),
                              ("Configurações lógicas", "Inferências físicas", "Tempo físico concluído (s)")):
        ax.bar([r["method"] for r in costs], [r[field] for r in costs])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=20)
    save(figure, "cost_by_strategy.svg")
