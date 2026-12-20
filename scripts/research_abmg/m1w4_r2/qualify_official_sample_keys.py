"""Real-IAD official sample-key qualification for ABMG M1-W4-R2.

Reads the local-only R1 train projection and authorized identity role manifests.
Never opens images, feature caches, test truth, or test JSON.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

PRODUCTS = ("porcelain_doll", "sim_card_set")
SAMPLE_PAT = r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_"
SAMPLE_RE = re.compile(SAMPLE_PAT)
R1_CAM = re.compile(r"_C([1-5])(?=_|\.)", re.IGNORECASE)
MANIFEST_KEYS = {"c64", "dataset_root", "json_sha256", "product", "schema", "stream_group_order", "stream_seed", "support", "support_seed"}
ROLE_NAMES = ("support", "c64", "legacy_calibration", "r2_test_stream", "prior_parameter_selection", "additional_protected_roles")

@dataclass(frozen=True)
class RoleEvidence:
    state: str
    sample_keys: frozenset[str] = frozenset()
    paths: frozenset[str] = frozenset()
    def status(self, sample: str, paths: set[str]) -> str:
        if self.state != "VERIFIED":
            return self.state
        return "VERIFIED_OVERLAP" if sample in self.sample_keys or bool(paths & self.paths) else "VERIFIED_CLEAR"

def norm(path: str) -> str:
    s = str(path or "").replace("\\", "/").lstrip("/")
    p = PurePosixPath(s)
    return "" if not s or p.is_absolute() or ".." in p.parts else p.as_posix()

def official_identity(path: str) -> tuple[str, int] | None:
    path = norm(path)
    if not path: return None
    matches = list(SAMPLE_RE.finditer(PurePosixPath(path).name))
    if len(matches) != 1: return None
    m = matches[0]
    c = re.search(r"_C([0-9])_", m.group(0))
    if c is None or int(c.group(1)) not in range(1, 6): return None
    return m.group(1), int(c.group(1))

def legacy_group(path: str) -> str | None:
    path = norm(path)
    if not path: return None
    name = PurePosixPath(path).name
    m = R1_CAM.search(name)
    if m is None: return None
    start = len(path) - len(name) + m.start(1)
    end = len(path) - len(name) + m.end(1)
    return path[:start] + "*" + path[end:]

def _path_projection(rows: list[dict[str, Any]]) -> tuple[set[str], set[str], int]:
    keys, paths, bad = set(), set(), 0
    for row in rows:
        p = norm(row.get("relative_path", "")); ident = official_identity(p)
        if ident is None: bad += 1
        else: keys.add(ident[0]); paths.add(p)
    return keys, paths, bad

def _test_projection(groups: list[dict[str, Any]]) -> tuple[set[str], set[str], int, bool]:
    keys, paths, bad = set(), set(), 0
    group_to_key, key_to_group = {}, {}
    group_to_legacy, legacy_to_group = {}, {}
    group_members, sample_members, legacy_members = defaultdict(set), defaultdict(set), defaultdict(set)
    path_seen = set()
    for group in groups:
        gid, views = str(group.get("group_id", "")), group.get("views", [])
        parsed = []
        if not gid or len(views) != 5:
            bad += 1
            continue
        for view in views:
            path = norm(view.get("relative_path", ""))
            identity = official_identity(path)
            legacy = legacy_group(path)
            camera = int(view.get("camera_id", -1))
            if identity is None or camera != identity[1] or legacy is None:
                bad += 1
                continue
            if path in path_seen:
                bad += 1
            path_seen.add(path)
            parsed.append((identity[0], camera, path, legacy))
        if (len(parsed) != 5 or sorted(row[1] for row in parsed) != [1, 2, 3, 4, 5]
                or len({row[2] for row in parsed}) != 5):
            bad += 1
            continue
        sample_keys = {row[0] for row in parsed}
        legacy_keys = {row[3] for row in parsed}
        if len(sample_keys) != 1 or len(legacy_keys) != 1:
            bad += 1
            continue
        sample_key, legacy_key = next(iter(sample_keys)), next(iter(legacy_keys))
        if gid in group_to_key and group_to_key[gid] != sample_key:
            bad += 1
        if sample_key in key_to_group and key_to_group[sample_key] != gid:
            bad += 1
        if gid in group_to_legacy and group_to_legacy[gid] != legacy_key:
            bad += 1
        if legacy_key in legacy_to_group and legacy_to_group[legacy_key] != gid:
            bad += 1
        group_to_key[gid], key_to_group[sample_key] = sample_key, gid
        group_to_legacy[gid], legacy_to_group[legacy_key] = legacy_key, gid
        keys.add(sample_key)
        for sample, camera, path, old_key in parsed:
            paths.add(path)
            member = (path, camera)
            group_members[gid].add(member)
            sample_members[sample].add(member)
            legacy_members[old_key].add(member)
    mapping_ok = bad == 0
    mapping_ok = mapping_ok and len(group_to_key) == len(key_to_group) == len(group_to_legacy) == len(legacy_to_group)
    mapping_ok = mapping_ok and all(
        group_members[gid] == sample_members[sample] == legacy_members[legacy]
        for gid, sample in group_to_key.items()
        for legacy in (group_to_legacy[gid],)
    )
    return keys, paths, bad, mapping_ok

def read_roles(role_root: Path, r2_root: Path, product: str) -> tuple[dict[str, RoleEvidence], dict[str, Any]]:
    missing = RoleEvidence("UNKNOWN_REQUIRED_PROJECTION_MISSING")
    try:
        run = json.loads((r2_root / "run_manifest.local-only.json").read_text(encoding="utf-8"))
        frozen_path = r2_root / "frozen_inputs.local-only.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        bound = hashlib.sha256(frozen_path.read_bytes()).hexdigest() == run.get("frozen_inputs_sha256")
        pinned = str(frozen[product]["role_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return {n: missing for n in ROLE_NAMES}, {"projection_verified": False, "reason": "R2_ROLE_BINDING_UNAVAILABLE"}
    paths = sorted(role_root.glob(f"real_attempt_*/{product}/role_manifest.json"))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if not paths or not bound or any(h != pinned for h in hashes):
        return {n: missing for n in ROLE_NAMES}, {"projection_verified": False, "reason": "R2_ROLE_HASH_MISMATCH_OR_INCOMPLETE", "manifest_count": len(paths)}
    try:
        data = json.loads(paths[0].read_text(encoding="utf-8"))
        if data.get("product") != product or set(data) != MANIFEST_KEYS: raise ValueError("unexpected role schema")
        support, support_paths, sbad = _path_projection(data["support"])
        c64, c64_paths, cbad = _path_projection(data["c64"])
        test, test_paths, tbad, test_mapping_ok = _test_projection(data["stream_group_order"])
        if sbad or cbad or tbad or not test_mapping_ok: raise ValueError("incomplete official role projection")
    except (OSError, ValueError, KeyError, TypeError):
        return {n: missing for n in ROLE_NAMES}, {"projection_verified": False, "reason": "ROLE_SAMPLE_KEY_OR_TEST_GROUP_VALIDATION_FAILED", "manifest_count": len(paths)}
    # Scoped R2 contract and exact pinned manifest enumerate only Support, C64, test.
    # C64 and the previously exposed test stream cover registered prior selection.
    parameter, parameter_paths = c64 | test, c64_paths | test_paths
    na = RoleEvidence("NOT_APPLICABLE_WITH_EVIDENCE")
    roles = {
        "support": RoleEvidence("VERIFIED", frozenset(support), frozenset(support_paths)),
        "c64": RoleEvidence("VERIFIED", frozenset(c64), frozenset(c64_paths)),
        "legacy_calibration": RoleEvidence("VERIFIED", frozenset(c64), frozenset(c64_paths)),
        "r2_test_stream": RoleEvidence("VERIFIED", frozenset(test), frozenset(test_paths)),
        "prior_parameter_selection": RoleEvidence("VERIFIED", frozenset(parameter), frozenset(parameter_paths)),
        "additional_protected_roles": na,
    }
    return roles, {
        "projection_verified": True, "reason": "R2_FROZEN_INPUTS_AND_ROLE_MANIFEST_HASHES_MATCH",
        "manifest_count": len(paths), "pinned_manifest_match_count": len(paths),
        "support_image_count": len(support_paths), "support_sample_key_count": len(support),
        "c64_image_count": len(c64_paths), "c64_sample_key_count": len(c64),
        "test_group_count": len(data["stream_group_order"]), "test_view_count": len(test_paths),
        "test_sample_key_count": len(test),
        "r2_test_group_mapping_exact_to_official_and_r1_path_rule": test_mapping_ok,
        "r2_test_group_identity_definition": "R2 group_id, official sample_key and R1 path group are one-to-one with equal member sets",
        "additional_role_inventory_status": "NOT_APPLICABLE_WITH_EVIDENCE",
        "additional_role_inventory_basis": "scoped R2 contract and pinned manifest list only support, c64, stream_group_order",
    }

def qualify_rows(records: list[dict[str, Any]], roles: dict[str, RoleEvidence], minimum_n: int = 9) -> dict[str, Any]:
    rows, unparseable = [], 0
    for src in records:
        p = norm(src.get("relative_path", "")); ident = official_identity(p); oldcalc = legacy_group(p)
        if ident is None or oldcalc is None: unparseable += 1; continue
        row = dict(src); row.update(path=p, sample=ident[0], parsed_camera=ident[1], oldcalc=oldcalc)
        row["oldid"] = str(src.get("legacy_group_id") or oldcalc)
        rows.append(row)
    by_sample, by_old = defaultdict(list), defaultdict(list)
    path_count, path_samples = Counter(), defaultdict(set)
    old_to_sample, sample_to_old, old_bad = defaultdict(set), defaultdict(set), set()
    for row in rows:
        by_sample[row["sample"]].append(row); by_old[row["oldid"]].append(row)
        path_count[row["path"]] += 1; path_samples[row["path"]].add(row["sample"])
        old_to_sample[row["oldid"]].add(row["sample"]); sample_to_old[row["sample"]].add(row["oldid"])
        if row["oldid"] != row["oldcalc"]: old_bad.add(row["oldid"])
    old_members = {k:{(r["path"],r["parsed_camera"]) for r in v} for k,v in by_old.items()}
    sample_members = {k:{(r["path"],r["parsed_camera"]) for r in v} for k,v in by_sample.items()}
    dup_paths = {s for p,n in path_count.items() if n > 1 for s in path_samples[p]}
    mapping = {}
    for sample, group in by_sample.items():
        olds = sample_to_old[sample]
        ok = len(olds)==1
        if ok:
            old=next(iter(olds)); ok = old not in old_bad and old_to_sample[old]=={sample} and old_members[old]==sample_members[sample]
        mapping[sample]=ok
    result, reasons, role_counts = [], Counter(), {name:Counter() for name in ROLE_NAMES}
    for sample, group in sorted(by_sample.items()):
        why=set(); cameras=sorted(r["parsed_camera"] for r in group); paths={r["path"] for r in group}
        complete=len(group)==5 and cameras==[1,2,3,4,5] and len(paths)==5
        if not complete: why.add("INCOMPLETE_OR_REPEATED_VIEW_SET")
        if any(int(r.get("camera_id",-1)) != r["parsed_camera"] for r in group): why.add("CAMERA_METADATA_MISMATCH")
        if not all(r.get("normal_status")=="NORMAL" for r in group): why.add("NOT_ALL_VIEWS_VERIFIED_NORMAL")
        if not mapping.get(sample,False): why.add("OFFICIAL_TO_R1_GROUP_MAPPING_CONFLICT")
        if sample in dup_paths: why.add("DUPLICATE_IMAGE_PATH")
        if any(r.get("known_duplicate",False) for r in group): why.add("KNOWN_DUPLICATE_OR_ALIAS")
        ids=defaultdict(set)
        for r in group:
            for name,value in (r.get("identity_fields") or {}).items():
                if value not in (None,""): ids[name].add(str(value))
        if any(len(v)>1 for v in ids.values()): why.add("EXPLICIT_IDENTITY_ALIAS_CONFLICT")
        states={}
        for name in ROLE_NAMES:
            ev=roles.get(name,RoleEvidence("UNKNOWN_REQUIRED_PROJECTION_MISSING"))
            states[name]=ev.status(sample,paths); role_counts[name][states[name]]+=1
            if states[name]=="VERIFIED_OVERLAP": why.add("ROLE_OVERLAP:"+name)
            if states[name]=="UNKNOWN_REQUIRED_PROJECTION_MISSING": why.add("ROLE_PROJECTION_UNKNOWN:"+name)
        dataset_identity=complete and mapping.get(sample,False) and "EXPLICIT_IDENTITY_ALIAS_CONFLICT" not in why
        for item in why: reasons[item]+=1
        result.append({
            "sample_key":sample,"relative_paths":sorted(paths),"cameras":cameras,
            "legacy_group_ids":sorted(sample_to_old[sample]),"normal_statuses":sorted({str(r.get("normal_status")) for r in group}),
            "official_to_r1_membership_exact":mapping.get(sample,False),
            "dataset_sample_identity_status":"DATASET_SAMPLE_IDENTITY_VERIFIED" if dataset_identity else "UNKNOWN_OR_CONFLICT",
            "physical_serial_identity_status":"INFERRED_NOT_INDEPENDENTLY_VERIFIED",
            "role_statuses":states,"eligible":not why,"exclusion_reasons":sorted(why),
        })
    eligible=sum(bool(g["eligible"]) for g in result)
    role_complete=all(ev.state!="UNKNOWN_REQUIRED_PROJECTION_MISSING" for ev in roles.values())
    return {
        "training_image_record_count":len(records),"official_sample_key_parseable_record_count":len(rows),
        "official_sample_key_unparseable_record_count":unparseable,
        "official_sample_key_parse_rate":len(rows)/len(records) if records else 0.0,
        "official_sample_key_count":len(by_sample),"r1_legacy_path_group_count":len(by_old),
        "official_legacy_mapping_exact_group_count":sum(mapping.values()),
        "official_legacy_mapping_conflict_group_count":sum(not x for x in mapping.values()),
        "complete_five_view_group_count":sum(len(g)==5 and sorted(r["parsed_camera"] for r in g)==[1,2,3,4,5] and len({r["path"] for r in g})==5 for g in by_sample.values()),
        "complete_normal_five_view_group_count":sum(len(g)==5 and sorted(r["parsed_camera"] for r in g)==[1,2,3,4,5] and len({r["path"] for r in g})==5 and all(r.get("normal_status")=="NORMAL" for r in g) for g in by_sample.values()),
        "support_overlap_group_count":role_counts["support"]["VERIFIED_OVERLAP"],
        "c64_overlap_group_count":role_counts["c64"]["VERIFIED_OVERLAP"],
        "legacy_calibration_overlap_group_count":role_counts["legacy_calibration"]["VERIFIED_OVERLAP"],
        "r2_test_overlap_group_count":role_counts["r2_test_stream"]["VERIFIED_OVERLAP"],
        "prior_parameter_selection_overlap_group_count":role_counts["prior_parameter_selection"]["VERIFIED_OVERLAP"],
        "known_duplicate_or_alias_group_count":sum("KNOWN_DUPLICATE_OR_ALIAS" in g["exclusion_reasons"] or "DUPLICATE_IMAGE_PATH" in g["exclusion_reasons"] for g in result),
        "required_unknown_role_group_count":sum(any(v=="UNKNOWN_REQUIRED_PROJECTION_MISSING" for v in g["role_statuses"].values()) for g in result),
        "role_status_counts":{k:dict(v) for k,v in role_counts.items()},"exclusion_reason_counts":dict(reasons),
        "final_eligible_normal_sample_count":eligible,"minimum_n9_support_met":eligible>=minimum_n,
        "role_projections_complete":role_complete,
        "physical_serial_identity":"INFERRED_NOT_INDEPENDENTLY_VERIFIED",
        "cross_role_pixel_duplicate_status":"UNVERIFIED_RESEARCH_LIMITATION_NO_SPECIFIC_CONFLICT_FOUND",
        "minimum_sample_gate":{"alpha":0.10,"n_minimum_computable":minimum_n,"k_at_n_minimum":9},
        "groups_local_only":result,
    }

def records_from_r1(product_data: dict[str, Any]) -> list[dict[str, Any]]:
    out=[]
    for group in product_data.get("groups",[]):
        for view in group.get("views",[]):
            out.append({"legacy_group_id":str(group.get("registered_identity_key","")),
                "relative_path":view.get("relative_path",""),"camera_id":int(view.get("camera_id",-1)),
                "normal_status":view.get("normal_status","UNKNOWN"),"identity_fields":view.get("identity_fields",{}),
                "known_duplicate":bool(group.get("known_duplicate_or_alias",False)) or bool(view.get("duplicate_reference")) or bool(view.get("duplicate_group_id"))})
    return out

def run(r1_path: Path, role_root: Path, r2_root: Path, minimum_n: int=9) -> tuple[dict[str,Any],dict[str,Any]]:
    old=json.loads(r1_path.read_text(encoding="utf-8"))
    if old.get("schema")!="abmg.m1w4_r1.private_training_qualification.v1" or old.get("privacy")!="local-only": raise ValueError("wrong R1 private train projection")
    private_products,safe_products={},{}
    for product in PRODUCTS:
        roles,audit=read_roles(role_root,r2_root,product)
        result=qualify_rows(records_from_r1(old["products"][product]),roles,minimum_n)
        safe={k:v for k,v in result.items() if k!="groups_local_only"}
        safe["r2_role_audit"]=audit
        safe["additional_parameter_selection_role_status"]=roles["prior_parameter_selection"].state
        safe["additional_protected_role_status"]=roles["additional_protected_roles"].state
        safe_products[product]=safe
        private_products[product]={"privacy":"local-only","product":product,
            "source_train_projection_sha256":old["products"][product].get("training_metadata_projection_sha256"),
            "r2_role_audit":audit,"groups":result["groups_local_only"],"summary":safe}
    ok=all(safe_products[p]["final_eligible_normal_sample_count"]>=minimum_n and safe_products[p]["role_projections_complete"] for p in PRODUCTS)
    private={"schema":"abmg.m1w4_r2.private_official_sample_key_qualification.v1","privacy":"local-only","verdict":"QUALIFIED_FOR_CALIBRATION" if ok else "NOT_EVALUABLE","minimum_n":minimum_n,"products":private_products}
    safe={"schema":"abmg.m1w4_r2.safe_qualification_summary.v1","verdict":private["verdict"],
        "identity_rule":"Real-IAD official sample_key_pat; product-namespaced",
        "physical_serial_identity":"INFERRED_NOT_INDEPENDENTLY_VERIFIED",
        "cross_role_pixel_duplicate_status":"UNVERIFIED_RESEARCH_LIMITATION_NO_SPECIFIC_CONFLICT_FOUND",
        "minimum_n":minimum_n,"products":safe_products}
    return private,safe

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--r1-whitelist",type=Path,required=True); p.add_argument("--role-root",type=Path,required=True); p.add_argument("--r2-run-root",type=Path,required=True); p.add_argument("--private-output",type=Path,required=True); p.add_argument("--safe-output",type=Path,required=True)
    a=p.parse_args(); private,safe=run(a.r1_whitelist,a.role_root,a.r2_run_root)
    a.private_output.parent.mkdir(parents=True,exist_ok=True); a.safe_output.parent.mkdir(parents=True,exist_ok=True)
    a.private_output.write_text(json.dumps(private,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    a.safe_output.write_text(json.dumps(safe,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(safe,ensure_ascii=False,indent=2))

if __name__=="__main__": main()