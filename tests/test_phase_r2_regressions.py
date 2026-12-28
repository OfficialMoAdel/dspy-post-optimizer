"""Regression tests for Phase R2 (P1): core engine, services, voice/container consistency, steering, diagnostics, and routing."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dspy
import pytest

from post_optimizer import utils
from post_optimizer.config.container import build_container
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.core import gepa_trainer, prompt_formatting, repair
from post_optimizer.core.angles import PairwiseTournamentOptimizer
from post_optimizer.core.fact_extractor import (
    FactExtractorModule,
    enrich_ingest_with_lm,
)
from post_optimizer.core.register_packs import get_register_pack, prompt_warmth_label
from post_optimizer.models import (
    CascadeDraft,
    CategoryEvaluation,
    EvaluationResult,
    GlossaryEntry,
    IngestedFactCandidate,
    IngestResult,
    OptimizationRecord,
    PairwiseMatchup,
    RouteRecommendation,
    TokenUsage,
)
from post_optimizer.platforms import (
    get_persona_preset,
    get_platform_profile,
    resolve_effective_dialect,
)
from post_optimizer.services import diagnostics, generation, routing, steering, voice, workspaces
from post_optimizer.shared.settings import normalize_settings


class _DummyLM(dspy.LM):
    def __init__(self, model: str = "openrouter/test/dummy") -> None:
        self.model = model
        self.history: List[Dict[str, Any]] = []
        self.kwargs: Dict[str, Any] = {}

    def copy(self, **kwargs: Any) -> "_DummyLM":
        clone = _DummyLM(self.model)
        clone.kwargs.update(self.kwargs)
        clone.kwargs.update(kwargs)
        return clone


def test_r2_1_voice_custom_dir_and_delete_rejects_typo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r2_voice.db"
    custom_profiles = tmp_path / "custom_profiles"
    custom_profiles.mkdir(parents=True, exist_ok=True)
    global_profiles = tmp_path / "global_profiles"
    global_profiles.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gepa_trainer, "COMPILED_PROFILES_DIR", str(global_profiles))

    # Write a profile strictly in custom_profiles (NOT global_profiles)
    (custom_profiles / "x_single_voice.json").write_text(
        json.dumps({"gen": {"signature": {"instructions": "Keep it punchy."}}}),
        encoding="utf-8",
    )

    c = build_container(
        db_path=str(db_path),
        data_dir=tmp_path,
        auto_migrate=True,
        compiled_profiles_dir=str(custom_profiles),
    )

    # Migration discovered the profile from custom_profiles_dir (#133)
    migrated = c.voice_profiles.list_voice_profiles(DEFAULT_WORKSPACE_ID, "x_single")
    assert len(migrated) == 1

    # get_profile_info & prepare_style_and_voice honor container.voice_artifacts.base_dir (#156)
    info = voice.get_profile_info("x_single", DEFAULT_WORKSPACE_ID, container=c)
    assert info.exists is True
    assert Path(info.path).parent == custom_profiles.resolve()

    ws = workspaces.resolve_workspace(DEFAULT_WORKSPACE_ID, container=c)
    _, use_gepa = voice.prepare_style_and_voice(
        workspace=ws,
        platform_id="x_single",
        query_text="docker compose",
        voice_strategy="gepa",
        use_compiled_voice=True,
        container=c,
    )
    assert use_gepa is True

    # Typo in platform_id must raise ValueError instead of deleting x_single (#157)
    with pytest.raises(ValueError, match="Unknown platform_id"):
        voice.delete_compiled_voice_profile("x_thred", DEFAULT_WORKSPACE_ID, container=c)
    assert (custom_profiles / "x_single_voice.json").exists()

    # Valid delete removes both artifact and SQLite row
    assert voice.delete_compiled_voice_profile("x_single", DEFAULT_WORKSPACE_ID, container=c) is True
    assert not (custom_profiles / "x_single_voice.json").exists()
    assert c.voice_profiles.list_voice_profiles(DEFAULT_WORKSPACE_ID, "x_single") == []


def test_r2_1_generation_dedupes_targets_uses_add_run_and_avoids_double_explorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r2_gen.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path, auto_migrate=False)

    # 1. cascade_repurpose deduplicates repeated targets preserving order (#79)
    captured_targets: List[str] = []

    class _StubRepurposer:
        last_usage = TokenUsage()

        def __call__(self, **kwargs: Any) -> List[CascadeDraft]:
            captured_targets.extend(kwargs["target_platform_ids"])
            return [
                CascadeDraft(
                    platform_id=pid,
                    platform_label=get_platform_profile(pid).short_label,
                    content=f"draft for {pid}",
                    kind="single",
                )
                for pid in kwargs["target_platform_ids"]
            ]

    resp = generation.cascade_repurpose(
        generation.CascadeRequest(
            anchor_content="Anchor post body",
            source_platform_id="x_single",
            target_platform_ids=[
                "linkedin_post",
                "facebook_post",
                "linkedin_post",
                "x_single",
                "facebook_post",
            ],
            generator_lm=_DummyLM(),
            repurposer_module=_StubRepurposer(),  # type: ignore[arg-type]
        ),
        container=c,
    )
    assert captured_targets == ["linkedin_post", "facebook_post"]
    assert [d.platform_id for d in resp.drafts] == ["linkedin_post", "facebook_post"]

    # 2. generate_post persists via add_run (NOT sync_runs) (#155)
    add_run_calls: List[int] = []
    orig_add_run = c.runs.add_run

    def _spy_add_run(record: OptimizationRecord, workspace_id: str = DEFAULT_WORKSPACE_ID) -> int:
        rid = orig_add_run(record, workspace_id)
        add_run_calls.append(rid)
        return rid

    def _forbid_sync_runs(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("generate_post should use add_run, not sync_runs")

    monkeypatch.setattr(c.runs, "add_run", _spy_add_run)
    monkeypatch.setattr(c.runs, "sync_runs", _forbid_sync_runs)

    class _FastOpt:
        def execute(self, input_text: str, **kwargs: Any) -> Any:
            from post_optimizer.models import OptimizationOutcome

            return OptimizationOutcome(
                best_content="Clean generated post",
                evaluation=EvaluationResult(
                    evaluations=[
                        CategoryEvaluation(
                            category="Clarity", score=8, weight=1.0, reasoning="clear"
                        )
                    ]
                ),
                iterations_run=1,
            )

    out1 = generation.generate_post(
        generation.GenerationRequest(
            input_text="Same idea twice in same second",
            platform_id="x_single",
            generator_lm=_DummyLM(),
            evaluator_lm=_DummyLM(),
            optimizer_override=_FastOpt(),
            save_run=True,
        ),
        container=c,
    )
    out2 = generation.generate_post(
        generation.GenerationRequest(
            input_text="Same idea twice in same second",
            platform_id="x_single",
            generator_lm=_DummyLM(),
            evaluator_lm=_DummyLM(),
            optimizer_override=_FastOpt(),
            save_run=True,
        ),
        container=c,
    )
    assert len(add_run_calls) == 2
    assert out1.run_id != out2.run_id

    # 3. build_optimizer pairwise constructs ParallelAngleExplorerModule only once (#80)
    explorer_creations = 0
    orig_explorer = generation.ParallelAngleExplorerModule

    def _counting_explorer(*args: Any, **kwargs: Any) -> Any:
        nonlocal explorer_creations
        explorer_creations += 1
        return orig_explorer(*args, **kwargs)

    monkeypatch.setattr(generation, "ParallelAngleExplorerModule", _counting_explorer)
    generation.build_optimizer(
        platform_id="x_single",
        workspace_id=DEFAULT_WORKSPACE_ID,
        strategy="pairwise",
        categories=["Clarity"],
        generator_lm=_DummyLM(),
        evaluator_lm=_DummyLM(),
        platform_context="ctx",
        adapter=None,
        style_examples=[],
        use_gepa=False,
    )
    assert explorer_creations == 1


def test_r2_2_steering_dialect_override_combined_input_and_container_history(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "r2_steer.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path, auto_migrate=False)
    c.runs.add_run(
        OptimizationRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            timestamp="2026-12-29 00:00:00",
            mode="single",
            platform_id="x_single",
            input_text="Docker Compose VPS migration tips",
            best_output="AI output",
            human_final_output="My authentic winning Docker Compose post",
            best_score=8.5,
            iterations_run=1,
            generator_model="openrouter/test/gen",
            evaluator_model="openrouter/test/eval",
            categories=["Clarity"],
        ),
        DEFAULT_WORKSPACE_ID,
    )

    gulf_pack = get_register_pack("gulf_tech_business")
    assert gulf_pack is not None

    # dialect_override wins over Gulf pack dialect and formal_calm warmth (#148)
    assert (
        resolve_effective_dialect(
            arabic_dialect="gulf_colloquial",
            register_pack=gulf_pack,
            warmth_level="formal_calm",
            dialect_override="egyptian_colloquial",
        )
        == "egyptian_colloquial"
    )

    # Language normalization works for uppercase " AR " (#49) and shared prompt_warmth_label (#50)
    assert prompt_warmth_label("educated_egyptian", "gulf_colloquial") == "educated_colloquial"
    assert prompt_warmth_label("educated_egyptian", "egyptian_colloquial") == "educated_egyptian"
    ar_ctx = prompt_formatting.build_platform_context_note(
        get_platform_profile("x_single"),
        get_persona_preset("tech_practitioner"),
        language=" AR ",
        arabic_dialect="egyptian_colloquial",
    )
    assert "Write strictly in natural Arabic" in ar_ctx

    captured: Dict[str, Any] = {}

    class _StubSteerer:
        last_usage = TokenUsage()

        def __call__(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                steered_post="بوست مصري جديد https://example.com",
                kept_hook=False,
                repaired=False,
                usage=TokenUsage(),
            )

    ws = workspaces.resolve_workspace(DEFAULT_WORKSPACE_ID, container=c)
    steering.apply_surgical_steering(
        preset_id="egyptian_arabic",
        original_concept="Docker Compose VPS migration",
        current_post="Check https://example.com for the customterm rollout",
        platform=get_platform_profile("x_single"),
        persona=get_persona_preset("tech_practitioner"),
        workspace=ws,
        output_language="ar",
        arabic_dialect="gulf_colloquial",
        fact_vault_text="",
        banned_phrases=[],
        steer_lm=_DummyLM(),
        adapter=None,
        voice_strategy="dynamic_few_shot",
        history_records=None,  # Must load via container (#144)
        register_pack=gulf_pack,
        workspace_glossary=[
            GlossaryEntry(
                workspace_id=ws.id,
                source="customterm",
                target="CustomTerm",
                kind="keep_english",
                priority=95,
            )
        ],
        warmth_level="formal_calm",
        steerer_module=_StubSteerer(),  # type: ignore[arg-type]
        container=c,
    )

    pctx = captured["platform_context"]
    assert "Egyptian Colloquial Arabic" in pctx
    assert "Gulf" not in pctx.split("Active Register Pack:")[0]
    # URL and glossary term present only in current_post still trigger rules (#57)
    assert "23 characters" in pctx
    assert "CustomTerm" in pctx
    # Dynamic few-shot loaded from container when history_records=None (#144)
    assert any("Docker Compose" in ex for ex in captured["style_examples"])


def test_r2_2_diagnostics_workspaces_and_routing_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Custom env_file key produces matching fingerprint (not "missing") (#95)
    custom_env = tmp_path / "custom.env"
    secret = "sk-or-custom-r2-key"
    custom_env.write_text(f"OPENROUTER_API_KEY={secret}\n", encoding="utf-8")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    c = build_container(db_path=str(tmp_path / "r2_diag.db"), data_dir=tmp_path)

    report = diagnostics.run_doctor(
        check_network=False,
        env_file=custom_env,
        container=c,
    )
    expected_fp = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]
    assert report.checks["api_key"]["configured"] is True
    assert report.checks["api_key"]["source"] == "env_file"
    assert report.checks["api_key"]["fingerprint"] == expected_fp

    # 2. Failed container resolution does NOT crash check_network=True (#152)
    monkeypatch.setattr(
        diagnostics,
        "resolve_container",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("DB locked")),
    )
    broken_report = diagnostics.run_doctor(check_network=True, env_file=custom_env)
    assert broken_report.healthy is False
    assert broken_report.checks["database"]["ok"] is False
    assert broken_report.checks["network"]["ok"] is False
    assert "DB locked" in broken_report.checks["network"]["error"]

    # 3. resolve_workspace raises ValueError (not AssertionError) if default missing (#81)
    class _EmptyWsRepo:
        def get_workspace(self, workspace_id: str) -> Any:
            return None

    fake_c = SimpleNamespace(workspaces=_EmptyWsRepo())
    with pytest.raises(ValueError, match="missing from storage"):
        workspaces.resolve_workspace(DEFAULT_WORKSPACE_ID, container=fake_c)  # type: ignore[arg-type]

    # 4. routing guards empty active_platform_ids (#75), captures usage (#60), uses container (#149)
    with pytest.raises(ValueError, match="at least one platform ID"):
        routing.recommend_content_route(
            input_text="idea",
            active_platform_ids=[],
            persona=get_persona_preset("tech_practitioner"),
            router_lm=_DummyLM(),
        )

    class _StubRouter:
        def __init__(self) -> None:
            self.last_usage = TokenUsage(
                prompt_tokens=12, completion_tokens=8, total_tokens=20, calls=1
            )

        def __call__(self, **kwargs: Any) -> RouteRecommendation:
            return RouteRecommendation(
                recommended_anchor="x_single",
                recommended_cascade=["linkedin_post"],
                suggested_parts=3,
                reasoning="fits X",
            )

    usage_out: List[TokenUsage] = []
    rec = routing.recommend_content_route(
        input_text="idea",
        active_platform_ids=["x_single", "linkedin_post"],
        persona=get_persona_preset("tech_practitioner"),
        router_lm=_DummyLM(),
        usage_out=usage_out,
        router_module=_StubRouter(),  # type: ignore[arg-type]
        container=c,
    )
    assert rec.recommended_anchor == "x_single"
    assert len(usage_out) == 1 and usage_out[0].total_tokens == 20


def test_r2_3_gepa_fact_extractor_repair_angles_and_settings_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. gepa_trainer tolerates non-dict `signature` values (#134, #135)
    p = tmp_path / "x_single_voice.json"
    p.write_text(
        json.dumps({"node": {"signature": "unexpected-string", "instructions": "Valid line"}}),
        encoding="utf-8",
    )
    assert "Valid line" in gepa_trainer._extract_instructions_from_saved_json(str(p))
    assert (
        gepa_trainer.get_compiled_voice_instructions(
            "x_single", base_dir=str(tmp_path)
        )
        == "Valid line"
    )

    # 2. FactExtractorModule normalizes string fact_lines and caps at 8 (#139)
    mod = FactExtractorModule()
    blob = "\n".join(f"[Product & Features] Concrete fact number {i}" for i in range(12))
    monkeypatch.setattr(
        mod,
        "extract",
        lambda **kw: SimpleNamespace(brief_summary="Short brief", fact_lines=blob),
    )
    brief, facts = mod(title="Doc", source_text="Body")
    assert brief == "Short brief"
    assert len(facts) == 8
    assert all(len(f.content) >= 4 for f in facts)

    # 3. enrich_ingest_with_lm keeps deterministic result + warning on LM error (#147)
    base_res = IngestResult(
        source_type="markdown",
        source_ref="note.md",
        title="Note",
        summary="Deterministic summary",
        raw_text="Raw body",
        extracted_facts=[
            IngestedFactCandidate(category="Product & Features", content="Saves 50% RAM")
        ],
    )

    class _BoomExtractor(FactExtractorModule):
        def forward(self, title: str, source_text: str) -> Any:
            raise RuntimeError("API timeout")

    fallback_res = enrich_ingest_with_lm(
        base_res, lm=_DummyLM(), extractor=_BoomExtractor()
    )
    assert fallback_res.summary == "Deterministic summary"
    assert len(fallback_res.extracted_facts) == 1
    assert any("AI fact refinement failed" in w for w in fallback_res.warnings)

    # 4. repair_single_draft preserves usage_delta if post-call validation raises (#25)
    class _PredWithUsage:
        repaired_post = "Short draft"
        visual_suggestion = ""

        def get_lm_usage(self) -> Dict[str, Any]:
            return {
                "dummy": {
                    "prompt_tokens": 15,
                    "completion_tokens": 10,
                    "total_tokens": 25,
                }
            }

    monkeypatch.setattr(
        repair.PostValidator,
        "validate_single",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("validator crash"))),
    )
    ex = dspy.Example(ctx="rules").with_inputs("ctx")
    _, _, val_res, usage_delta = repair.repair_single_draft(
        predictor=lambda **kw: _PredWithUsage(),
        ex=ex,
        prof=get_platform_profile("x_single"),
        context_key="ctx",
        output_field="repaired_post",
        feedback="fix length",
        active_lm=None,
    )
    assert val_res.is_valid is False
    assert usage_delta.total_tokens == 25

    # 5. PairwiseTournamentOptimizer honors should_stop between stages (#31)
    judge_calls = 0

    class _StubExplorer:
        last_usage = TokenUsage()

        def draft_angles(self, **kwargs: Any) -> Any:
            cands = [
                {"angle": "A", "draft": "Draft A", "valid": "yes"},
                {"angle": "B", "draft": "Draft B", "valid": "yes"},
                {"angle": "C", "draft": "Draft C", "valid": "yes"},
            ]
            return cands, ["Draft A", "Draft B", "Draft C"], TokenUsage()

    class _StubJudge:
        last_usage = TokenUsage()

        def __call__(self, **kwargs: Any) -> PairwiseMatchup:
            nonlocal judge_calls
            judge_calls += 1
            return PairwiseMatchup(
                candidate_a_label="A",
                candidate_b_label="B",
                winner="A",
                reasoning="better",
            )

    eval_called = False

    class _StubEval:
        last_usage = TokenUsage()

        def __call__(self, **kwargs: Any) -> EvaluationResult:
            nonlocal eval_called
            eval_called = True
            return EvaluationResult(
                evaluations=[
                    CategoryEvaluation(
                        category="Clarity", score=8, weight=1.0, reasoning="ok"
                    )
                ]
            )

    # Stop right after first judge matchup (before 2nd matchup & before final eval)
    pw_opt = PairwiseTournamentOptimizer(
        angle_explorer=_StubExplorer(),  # type: ignore[arg-type]
        pairwise_judge=_StubJudge(),  # type: ignore[arg-type]
        evaluator=_StubEval(),  # type: ignore[arg-type]
        categories=["Clarity"],
        generator_lm=_DummyLM(),
        evaluator_lm=_DummyLM(),
    )
    pw_outcome = pw_opt.execute("test idea", should_stop=lambda: judge_calls >= 1)
    assert judge_calls == 1
    assert eval_called is False
    assert pw_outcome.early_stopped is True
    assert pw_outcome.best_content == "Draft A"

    # 6. normalize_settings handles explicit active_platforms: null (#97)
    norm = normalize_settings({"active_platforms": None})
    assert len(norm["active_platforms"]) >= 1
    assert norm["platform_id"] in norm["active_platforms"]
    _ = utils
