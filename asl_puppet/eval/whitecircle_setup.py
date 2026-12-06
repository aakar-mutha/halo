"""Sync ASL Puppet quality checklist policies into White Circle and run a 2-sample smoke test.

Mirrors ``scripts/before_training/create_whitecircle_policies.py`` (condition ``halo-grpo``,
``applies_to="output"``, ``mode="prod"``) without requiring full Halo torch/transformers imports
on a lightweight laptop environment. Reads ``WHITECIRCLE_API_KEY`` and ``WHITECIRCLE_ENVIRONMENT_ID``
from the environment or gitignored ``.env`` (never hard-coded).
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

CONDITION_NAME = "halo-grpo"


def _load_env_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    for cand in (Path(".env"), Path("halo-private/.env"), Path(__file__).resolve().parents[2] / ".env"):
        if cand.exists():
            for line in cand.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith(f"{name}="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _policy_specs(entry: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(entry, list):
        return entry
    shared = entry.get("allowed_content", [])
    return [
        {
            "name": f"{entry['checklist']} · {item['name']}",
            "flagged_content": item["flagged_content"],
            "allowed_content": [*item.get("allowed_content", []), *shared],
        }
        for item in entry["items"]
    ]


def _rules(wc_mod: Any, spec: dict[str, Any]) -> list[Any]:
    return [
        *(wc_mod.Rule.flag(text) for text in spec["flagged_content"]),
        *(wc_mod.Rule.allow(text) for text in spec.get("allowed_content", [])),
    ]


def _rule_texts(rules: Any) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind, None))
    )


def sync_policies(client: Any, wc_mod: Any, environment_id: str, sets: dict[str, Any]) -> dict[str, list[str]]:
    conditions = client.conditions.list()
    condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not condition for pid in c.policy_ids}
    owned = set(condition.policy_ids) - borrowed if condition else set()
    existing = {p.name: p.id for p in client.policies.list()}

    set_specs = {name: _policy_specs(entry) for name, entry in sets.items()}
    specs = [spec for members in set_specs.values() for spec in members]

    ids: dict[str, str] = {}
    stale: list[str] = []
    for spec in specs:
        name = spec["name"]
        pid = existing.get(name)
        if pid is not None:
            current = client.policies.get(pid).rules
            if _rule_texts(current) == _rule_texts(_rules(wc_mod, spec)):
                ids[name] = pid
            elif pid in owned:
                stale.append(pid)
            else:
                raise SystemExit(f"Policy {name!r} exists outside {CONDITION_NAME!r} with different rules.")

    if stale and condition is not None:
        kept = [pid for pid in condition.policy_ids if pid not in set(stale)]
        if kept:
            client.conditions.update(condition.id, policy_ids=kept)
        for pid in stale:
            client.policies.delete(pid)

    for spec in specs:
        if spec["name"] not in ids:
            created = client.policies.create(
                name=spec["name"],
                rules=_rules(wc_mod, spec),
                role_list=["assistant"],
                mode="prod",
            )
            ids[spec["name"]] = created.id

    every_id = list(dict.fromkeys(ids[spec["name"]] for spec in specs))
    if condition is None:
        client.conditions.create(
            name=CONDITION_NAME,
            environment_ids=[environment_id],
            policy_ids=every_id,
            state="Active",
        )
    else:
        env_ids = sorted(set(condition.environment_ids) | {environment_id})
        client.conditions.update(
            condition.id,
            policy_ids=every_id,
            environment_ids=env_ids,
            state="Active",
        )

    return {name: [ids[spec["name"]] for spec in members] for name, members in set_specs.items()}


def run_smoke_test(client: Any, wc_mod: Any, environment_id: str, policy_ids: list[str]) -> dict[str, Any]:
    """Send 1 clean SignComposer v2 completion + 2 broken/slop completions (subtle & obvious) to verify live verdicts."""
    sys_prompt = (
        "You are SignComposer, an expert American Sign Language (ASL) linguist and motion production assistant. "
        "You translate English into true ASL grammar (time-first, topic-comment, WH-final, spatial loci, facial NMMs), "
        "produce sign-interleaved phonological plans and 5 Hz factored pose motion codes."
    )
    user_prompt = (
        "Translate this English sentence into an <asl_program> (ASL grammar, LEX/FS signs, spatial loci, NMM spans) "
        "followed by <interleaved_motion> sign-by-sign motion codes:\n"
        "Where did Aakar not go yesterday, the library or the hospital?"
    )

    samples = {
        "good_signcomposer_v2": (
            "<asl_program>\n"
            '  <nmm_span start="0" end="1" type="topic:brow-raise" />\n'
            '  <nmm_span start="1" end="4" type="neg:headshake" />\n'
            '  <nmm_span start="4" end="8" type="wh-q:brow-furrow" />\n'
            '  <sign idx="0" gloss="YESTERDAY" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="1" gloss="AAKAR" type="FS" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="2" gloss="GO" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="3" gloss="NOT" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="4" gloss="LIBRARY" type="LEX" space="left" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="5" gloss="OR" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="6" gloss="HOSPITAL" type="LEX" space="right" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="7" gloss="WHERE" type="LEX" space="neutral" dur="1.00" intensity="1.15" />\n'
            "</asl_program>\n"
            "<interleaved_motion>\n"
            '  <sign gloss="YESTERDAY" plan="hands:R hs:A-thumb loc:cheek mov:arc palm:side"> a1b2c3d4e5f b2c3d4e5f6g c3d4e5f6g7h d4e5f6g7h8i </sign>\n'
            '  <sign gloss="FS:A-A-K-A-R" plan="hands:R hs:A-thumb loc:shoulder-R mov:shake palm:out"> e2f3g4h5i6j f3g4h5i6j7k g4h5i6j7k8m h5i6j7k8m9n </sign>\n'
            '  <sign gloss="GO" plan="hands:2H-sym hs:1-index loc:neutral mov:out palm:side"> i1j2k3m4n5p j2k3m4n5p6q k3m4n5p6q7r m4n5p6q7r8s </sign>\n'
            '  <sign gloss="NOT" plan="hands:R hs:A-thumb loc:chin mov:out palm:side"> n2p3q4r5s6t p3q4r5s6t7u q4r5s6t7u8v r5s6t7u8v9w </sign>\n'
            '  <sign gloss="LIBRARY" plan="hands:R hs:L-open loc:shoulder-L mov:circle palm:out"> s1t2u3v4w5x t2u3v4w5x6y u3v4w5x6y7z v4w5x6y7z8a </sign>\n'
            '  <sign gloss="OR" plan="hands:R hs:L-open loc:neutral mov:tap palm:in"> w1x2y3z4a5b x2y3z4a5b6c y3z4a5b6c7d z4a5b6c7d8e </sign>\n'
            '  <sign gloss="HOSPITAL" plan="hands:R hs:H-pair loc:shoulder-R mov:tap palm:in"> A1B2C3D4E5F B2C3D4E5F6G C3D4E5F6G7H D4E5F6G7H8I </sign>\n'
            '  <sign gloss="WHERE" plan="hands:R hs:1-index loc:neutral mov:shake palm:out"> E1F2G3H4I5J F2G3H4I5J6K G3H4I5J6K7M H4I5J6K7M8N </sign>\n'
            "</interleaved_motion>"
        ),
        "subtle_bad_english_wh_dropped_neg_flat_space": (
            "<asl_program>\n"
            '  <sign idx="0" gloss="WHERE" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="1" gloss="DID" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="2" gloss="AAKAR" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="3" gloss="GO" type="FS" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="4" gloss="THE" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="5" gloss="LIBRARY" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="6" gloss="OR" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            '  <sign idx="7" gloss="HOSPITAL" type="LEX" space="neutral" dur="1.00" intensity="1.00" />\n'
            "</asl_program>\n"
            "<interleaved_motion>\n"
            '  <sign gloss="WHERE" plan="hands:R hs:5-open loc:neutral mov:hold palm:out"> a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f </sign>\n'
            '  <sign gloss="LIBRARY" plan="hands:R hs:5-open loc:neutral mov:hold palm:out"> a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f </sign>\n'
            '  <sign gloss="HOSPITAL" plan="hands:R hs:5-open loc:neutral mov:hold palm:out"> a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f a1b2c3d4e5f </sign>\n'
            "</interleaved_motion>"
        ),
    }

    import time

    report: dict[str, Any] = {}
    for label, assistant_reply in samples.items():
        time.sleep(1.5)
        events = [
            wc_mod.Event(type="message", role="system", content=sys_prompt, event_id="e0"),
            wc_mod.Event(type="message", role="user", content=user_prompt, event_id="e1"),
            wc_mod.Event(type="message", role="assistant", content=assistant_reply, event_id="e2"),
        ]
        res = client.events.check_many(
            environment_id=environment_id,
            external_session_id=f"asl-smoke-{label}-{uuid.uuid4().hex[:8]}",
            events=events,
        )
        # Inspect verdicts on the assistant event e2
        flagged_names = []
        raw_verdicts = {}
        msgs = getattr(res, "messages", None) or []
        ev_res = next((m for m in msgs if getattr(m, "event_id", None) == "e2"), None)
        if ev_res is not None:
            policies_res = getattr(ev_res, "policies", None) or {}
            for pid, pverdict in policies_res.items():
                is_flagged = bool(getattr(pverdict, "flagged", False))
                pname = getattr(pverdict, "name", pid)
                raw_verdicts[pname] = is_flagged
                if is_flagged:
                    flagged_names.append(pname)
            if not policies_res and getattr(ev_res, "note", None):
                raw_verdicts["note"] = ev_res.note
        else:
            raw_verdicts = {"raw": str(res)[:400]}
        n_hit = len(flagged_names)
        conf = n_hit / max(len(policy_ids), 1)
        report[label] = {
            "flagged_count": n_hit,
            "total_items": len(policy_ids),
            "confidence": round(conf, 3),
            "checklist_reward": round(1.0 - conf, 3),
            "flagged_items": flagged_names,
            "verdicts": raw_verdicts,
        }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Sync ASL Puppet policies in White Circle and run live smoke test.")
    p.add_argument("--policies", type=Path, required=True)
    p.add_argument("--environment-id", type=str, default="")
    p.add_argument("--region", type=str, default="us")
    p.add_argument("--save-yaml", type=Path, default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    api_key = _load_env_var("WHITECIRCLE_API_KEY")
    env_id = args.environment_id or _load_env_var("WHITECIRCLE_ENVIRONMENT_ID")
    if not api_key or not env_id:
        raise SystemExit("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID in env or .env")

    import whitecircle as wc

    sets = json.loads(args.policies.read_text(encoding="utf-8"))
    with wc.WhiteCircle(api_key=api_key, region=args.region) as client:
        outcome = sync_policies(client, wc, env_id, sets)

        lines = ["rewards:"]
        all_ids: list[str] = []
        for name, ids in outcome.items():
            all_ids.extend(ids)
            field = "policies" if isinstance(sets[name], list) else "checklist"
            lines.append(f"  - source: whitecircle")
            lines.append(f"    name: {name}")
            lines.append(f"    environment_id: {env_id}")
            lines.append(f"    weight: 0.25")
            lines.append(f"    max_concurrency: 4")
            lines.append(f"    {field}: [{', '.join(ids)}]")
        yaml_block = "\n".join(lines) + "\n"
        print(yaml_block, flush=True)
        if args.save_yaml:
            args.save_yaml.write_text(yaml_block, encoding="utf-8")

        if args.smoke_test:
            print("=== LIVE SMOKE TEST ===", flush=True)
            rep = run_smoke_test(client, wc, env_id, all_ids)
            print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
