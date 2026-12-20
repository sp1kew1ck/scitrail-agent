"""Score frozen course confirmation, paired arbitration, and memory interventions."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean

from scitrail.agent import AgentRun, Facts, atomic, same
from scitrail.course import BENCH, active, eq, load
from scitrail.model import LOCAL, Ledger, Models
from scitrail.repository import Repository, digest
from scripts.confirm_course import ARMS, FREEZE, INPUT, MAX_OUTPUT, OUTPUT, ROOT, RUBRIC, RUNS, TARIFF, freeze, identity
from scripts.plot_course_v2 import charts
from scripts.score_course_v4 import authentic_source, extract, grade_behavior, review_case

STAGES = (4, 9, 13)


def atoms(snapshot, rubric, stage):
    rows = active(snapshot)
    result = {}
    for key, spec in rubric["facts"].items():
        if spec["ready"] > stage or spec.get("unresolved"):
            continue
        subjects = [f"method.{i+1}" for i in range(len(spec["items"]))] if key == "method" else [key]
        for name in subjects:
            row, values = extract(rows, rubric, name)
            result[name] = None if row is None else any(eq(row["value"], value) for value in values)
    return result


def measure_memory(trace, rubric):
    states = {s["step"]: s["active"] for s in trace["steps"]}
    checks = [atoms(states[phase], rubric, phase) for phase in STAGES]
    f1 = {}
    for step, scores in zip(STAGES, checks):
        count = len(scores) + sum(value is not None for value in scores.values())
        f1[step] = 2 * sum(value is True for value in scores.values()) / count if count else 1.0
    retained = []
    for old, new in zip(checks, checks[1:]):
        keys = [key for key, value in old.items() if value is True and key in new]
        retained.append({"opportunities": len(keys), "retained": sum(new[key] is True for key in keys)})
    return {"by_stage": f1, "stage_f1": mean(f1.values()), "retention": retained}


def replay(events, invalidate):
    memory, remap, artifacts = Facts([], [], invalidate), {}, {}
    reads, opportunities, revisions = 0, 0, 0

    def effective():
        live, stale = memory.active(), set()
        while True:
            expanded = stale | {ref for ref, row in live.items()
                                if any(dep not in live or dep in stale for dep in row["depends"])}
            if expanded == stale:
                return set(live) - stale
            stale = expanded

    for event in events:
        if event["type"] == "accept":
            fact = deepcopy(event["fact"])
            fact["depends"] = [remap.get(ref, ref) for ref in fact["depends"]]
            live = effective()
            reads += bool(set(fact["depends"]) - live)
            old = memory.current(fact["scope"], fact["key"])
            if old and not same(old["value"], fact["value"]):
                revisions += 1
                opportunities += any(old["ref"] in row["depends"] for row in memory.active().values()) or any(
                    old["ref"] in refs for refs in artifacts.values())
            row = memory.accept(fact)
            remap[event["result"]] = row["ref"]
        elif event["type"] == "artifact":
            artifacts[event["kind"]] = [remap.get(ref, ref) for ref in event["refs"]]
    live = effective()
    active_refs = set(memory.active())
    return {"revision_opportunities": opportunities, "revisions": revisions,
            "stale_dependency_events": reads,
            "stale_documents": [kind for kind, refs in artifacts.items() if set(refs) - live],
            "published_documents_with_stale_dependencies": [
                kind for kind, refs in artifacts.items() if set(refs) <= active_refs and set(refs) - live
            ],
            "stale_active_facts": sorted(set(memory.active()) - live)}


def controls():
    rows = []
    for name, behavior in (
        ("configuration_model_graph", "duplicate"), ("preprocessing_batch_runbook", "other_scope"),
        ("mode_optimizer_notes", "unrelated"), ("option_method_notes", "rejected")
    ):
        for positive in (True, False):
            ref = Facts([], [], True)
            def add(key, value, depends=(), scope="run"):
                return ref.accept({"key": key, "scope": scope, "value": value, "depends": list(depends),
                                   "evidence": ["fixture"]})["ref"]
            parent = add("selector", 2)
            derived = add("implementation", "old", [parent])
            leaf = add("effect", True, [derived])
            ref.events.append({"type": "artifact", "kind": name, "refs": [leaf]})
            if positive:
                add("selector", 4)
            elif behavior == "duplicate":
                add("selector", 2)
            elif behavior == "other_scope":
                add("selector", 4, scope="other")
            elif behavior == "unrelated":
                add("other", True)
            else:
                ref.events.append({"type": "candidate", "fact": {"key": "selector", "value": 4}})
            add("handoff", True, [leaf])
            outcomes = {str(on): replay(ref.events, on) for on in (True, False)}
            expected = int(positive)
            assert all(len(r["stale_documents"]) == expected for r in outcomes.values())
            assert not outcomes["True"]["published_documents_with_stale_dependencies"]
            assert len(outcomes["False"]["published_documents_with_stale_dependencies"]) == expected
            assert (len(outcomes["False"]["stale_active_facts"]) > len(outcomes["True"]["stale_active_facts"])) == positive
            rows.append({"name": name, "revision": positive, "events": ref.events, "outcomes": outcomes})
    return rows


def verify(out):
    receipt = load(FREEZE)
    if freeze() != receipt:
        raise ValueError("Runtime or evaluator differs from freeze.")
    assignment = load(out / "assignments.json")
    if "trace_protocol_digest" in assignment:
        raise ValueError("For the submission archive, run python -m scripts.recompute_submission from code/. "
                         "This diagnostic expects a new run with its shadow and control data.")
    if assignment["freeze"] != receipt:
        raise ValueError("Allocation differs from the freeze.")
    return receipt, assignment["models"]


def inputs():
    for row in load(INPUT):
        task = row["task"]
        yield row["id"], task, Repository(BENCH / row["root"], task["revision"])


def trial(out, case, task, repo, arm, provider, receipt):
    path = out / arm / case / "trace.json"
    t = load(path)
    if (not t.get("completed") or t["identity"] != identity(repo, task, arm, provider, receipt)
            or t["case"] != task or [s["step"] for s in t["steps"]] != list(range(1, 16))):
        raise ValueError(f"Invalid or unfinished trial: {path}")
    for call in t["calls"]:
        expected = provider if arm == "large" or (arm.startswith("mixed") and call["role"] == "verifier") else LOCAL
        if call["model"] != expected or call.get("served_model") != expected:
            raise ValueError(f"Unmatched provider: {path} {call.get('served_model')}")
    return t, path


def shadow(out):
    receipt, models = verify(out)
    rules, gold = load(OUTPUT), load(RUBRIC)
    selected = []
    for case, task, repo in inputs():
        trace, _ = trial(out, case, task, repo, "mixed", models[case], receipt)
        primary = rules[case]["primary"]
        pick = next((r for r in trace["reviewed"] if r["review_kind"] == "independent"
                     and any(field.split(".")[0] == r["fact"]["key"] for spec in primary.values()
                             for field in spec["answers"])), None)
        selected.append((case, task, repo, trace, pick, primary))

    def compare(item):
        case, task, repo, trace, pick, primary = item
        directory = out / "shadow" / case
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / "pair.json"
        if result.is_file():
            return
        if not pick:
            atomic(result, {"case": case, "status": "no_eligible_verification"})
            return
        client = Models(Ledger(ROOT / "private/quota.sqlite3"), max_output=MAX_OUTPUT)
        packet = pick["packet"]
        target = pick["fact"]["key"]
        impacted = {k: v for k, v in primary.items()
                    if any(f.split(".")[0] == target for f in v["answers"])}
        outcomes = {}
        for mode, model in (("small", LOCAL), ("large", models[case])):
            leaf = directory / mode
            arm = AgentRun(repo, task, leaf, mode, client, models[case], protocol_fingerprint=receipt["digest"])
            answer_file = leaf / "decision.json"
            if answer_file.is_file():
                outcomes[mode] = load(answer_file)
                continue
            arm.state["evidence"] = {tag: deepcopy(row) for tag, row in trace["evidence"].items()
                                     if int(tag[1:]) <= packet["evidence_size"]}
            old = packet["previous"]
            if "ref" in old:
                arm.facts.rows.append(deepcopy(old))
            proposal = deepcopy(pick["fact"])
            proposal["depends"] = []
            answer = arm.call("verifier", packet["instruction"] + " Use only the fixed supplied evidence.",
                              packet["context"], verify=True, visible=packet["visible"])
            accepted, answer = arm.adjudicate(proposal, old if "ref" in old else None,
                                               answer, packet["visible"], independent=True)
            chosen = next((r for r in arm.facts.rows if r["ref"] == accepted), None)
            updated = {(chosen["scope"], chosen["key"]): chosen} if chosen else {}
            source = authentic_source(arm.state["evidence"], repo)
            outcome = {k: grade_behavior(updated, gold[case], v, source, repo.revision)["status"]
                       for k, v in impacted.items()}
            prior = {(old["scope"], old["key"]): old} if "ref" in old else {}
            before = {k: grade_behavior(prior, gold[case], v, authentic_source(trace["evidence"], repo),
                                        repo.revision)["status"] for k, v in impacted.items()}
            arm.save()
            outcomes[mode] = {"provider": model, "accepted": accepted, "answer": answer,
                              "usage": arm.state["calls"][-1]["usage"], "before": before, "behaviors": outcome,
                              "supported": all(status == "supported" for status in outcome.values())}
            atomic(answer_file, outcomes[mode])
        atomic(result, {"case": case, "status": "paired", "key": target, "trigger": pick["reason"],
                        "visible": packet["visible"], "outcomes": outcomes})
        print("shadow", case, model, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(compare, selected))


def costs(calls):
    by_model = {}
    for call in calls:
        use = call.get("usage") or {}
        counts = by_model.setdefault(call["model"], Counter())
        counts.update({"calls": 1, "input": use.get("prompt_tokens", 0),
                       "output": use.get("completion_tokens", 0),
                       "reasoning": (use.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                       "retries": len(call.get("attempts", [])), "seconds": call.get("seconds", 0),
                       "missing_usage": int(not all(k in use for k in ("prompt_tokens", "completion_tokens")))})
    fee = sum((x["input"] * TARIFF[m][0] + x["output"] * TARIFF[m][1])
              for m, x in by_model.items() if m != LOCAL) / 1e6
    return by_model, fee


def paired(table, first, second):
    return {label: [case for case in table if [table[case][arm]["task_success"] for arm in (first, second)] == flags]
            for label, flags in (("both", [True, True]), ("only_first", [True, False]),
                                 ("only_second", [False, True]), ("neither", [False, False]))}


def analyze(out):
    receipt, models = verify(out)
    rules, gold = load(OUTPUT), load(RUBRIC)
    table, metrics, fixed_events = {}, {}, []
    group_calls = {arm: [] for arm in ARMS}
    indexes = {arm: [] for arm in ARMS}
    failures = []
    for case, task, repo in inputs():
        table[case] = {}
        for arm in ARMS:
            t, path = trial(out, case, task, repo, arm, models[case], receipt)
            row = review_case(t, gold[case], rules[case], path.parent, repo)
            row.update(measure_memory(t, gold[case]), provider=models[case])
            row["reviews"] = [{k: r.get(k) for k in ("reason", "accepted", "review_kind", "call")}
                              | {"key": r["fact"]["key"], "model": t["calls"][r["call"]]["model"]}
                              for r in t["reviewed"]]
            table[case][arm] = row
            group_calls[arm].extend(t["calls"])
            indexes[arm].append({"case": case, "path": f"{case}/trace.json",
                                 "sha256": digest(t), "assigned_strong": models[case]})
            if arm == "mixed":
                fixed_events.append({"case": case, "on": replay(t["events"], True),
                                     "off": replay(t["events"], False)})
            for k, d in row["primary"].items():
                if d["status"] != "supported":
                    failures.append({"arm": arm, "case": case, "key": k, **d})
    for arm in ARMS:
        all_rows = [r[arm] for r in table.values()]
        calls = group_calls[arm]
        by_model, fee = costs(calls)
        kept = [x for r in all_rows for x in r["retention"]]
        diffs = [d for r in all_rows for d in r["primary"].values()]
        success = sum(r["task_success"] for r in all_rows)
        metrics[arm] = {"finished": len(all_rows), "passed": success, "task_success_rate": success / len(all_rows),
                        "memory_f1": mean(r["stage_f1"] for r in all_rows),
                        "retained": sum(x["retained"] for x in kept),
                        "retention_opportunities": sum(x["opportunities"] for x in kept),
                        "supported": sum(d["status"] == "supported" for d in diffs),
                        "document_delivery": sum(r["document_delivery"] for r in all_rows),
                        "core_and_delivery": sum(r["task_and_delivery"] for r in all_rows),
                        "total_tokens": sum(r["input"] + r["output"] for r in by_model.values()),
                        "total_calls": len(calls), "cloud_calls": sum(c["model"] != LOCAL for c in calls),
                        "cost_cny": fee}
        atomic(out / arm / "trace.json", {"freeze": receipt, "arm": arm, "cases": indexes[arm]})
        atomic(out / arm / "usage.json", by_model)
    pairings = {f"{a}_vs_{b}": paired(table, a, b) for a, b in (
        ("large", "small"), ("mixed", "small"), ("mixed", "large"), ("mixed", "mixed-no-invalidation"))}
    breakdown = {}
    for key, label in (("family", lambda row: row["root"].split("/")[-1]), ("model", lambda row: models[row["id"]])):
        bins = {}
        for row in load(INPUT):
            bins.setdefault(label(row), []).append(row["id"])
        breakdown[key] = {name: {"count": len(ids), "passed": {arm: sum(table[i][arm]["task_success"]
                                                                      for i in ids) for arm in ARMS}}
                          for name, ids in bins.items()}
    breakdown["without_family"] = {name: paired({k: v for k, v in table.items()
                                                if k not in {r["id"] for r in load(INPUT) if r["root"].endswith("/" + name)}},
                                               "mixed", "small")
                                   for name in breakdown["family"]}
    shadow_rows = [load(out / "shadow" / case / "pair.json") for case in table]
    shadow_tally = Counter()
    for row in shadow_rows:
        if row["status"] != "paired":
            shadow_tally[row["status"]] += 1
        else:
            s, l = (row["outcomes"][arm]["supported"] for arm in ("small", "large"))
            shadow_tally[("both" if s and l else "small_only" if s else "large_only" if l else "neither")] += 1
    control_rows = controls()
    atomic(out / "summary.json", {"freeze": receipt, "metrics": metrics, "cases": table, "paired": pairings,
                                 "strata": breakdown, "failures": failures, "shadow_counts": shadow_tally,
                                 "shadow": shadow_rows, "offline_replay": fixed_events, "controls": control_rows,
                                 "tariff_cny_per_million": TARIFF})
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", *metrics["small"]])
        writer.writeheader()
        writer.writerows({"arm": arm, **row} for arm, row in metrics.items())
    charts(out, {mode: metrics[mode] for mode in ("small", "large", "mixed")}, len(table))
    print(json.dumps({"metrics": metrics, "shadow_counts": shadow_tally}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("shadow", "score", "controls"))
    p.add_argument("--out", type=Path, default=RUNS)
    a = p.parse_args()
    if a.command == "controls":
        print(json.dumps({"checked": len(controls())}))
    else:
        try:
            if a.command == "shadow":
                shadow(a.out)
            else:
                analyze(a.out)
        except (FileNotFoundError, ValueError) as error:
            p.error(str(error))


if __name__ == "__main__":
    main()
