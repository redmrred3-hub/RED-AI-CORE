"""Stage 8->9 Blender Intelligence orchestrator, optional LLM planner bridge, and bundle exporter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

from blender.operations.nlu import IntentUnderstandingEngine, ParsedIntent
from blender.operations.planner import (
    ClarificationEngine,
    ConversationContextManager,
    DependencyResolver,
    ExecutionFeedbackEngine,
    PlanStep,
    SceneUnderstandingEngine,
    SelfCorrectionEngine,
    TaskPlan,
    TaskPlanningEngine,
)
from blender.validation.schema import ACTION_SPECS, validate_blender_operation
from core.exceptions import SecurityError, ValidationError


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse the first valid JSON object from raw model text."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from LLM provider.")

    fence = _JSON_BLOCK_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("Response does not contain a JSON object.")
    candidate = text[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON payload must be an object.")
    return parsed


class LLMBridgeProvider:
    """Provider-independent structured JSON planner with strict schema validation and safe fallback."""

    def __init__(
        self,
        core: Any,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_sec: float = 15.0,
        transport: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], str]] = None,
    ):
        self.core = core
        cfg = core.config.get("llm", {}) if hasattr(core, "config") else {}
        if not isinstance(cfg, dict):
            cfg = {}
        self.provider = (
            provider
            or os.environ.get("RED_AI_LLM_PROVIDER")
            or str(cfg.get("provider", "auto"))
        ).strip().lower()
        self.model = (
            model
            or os.environ.get("RED_AI_LLM_MODEL")
            or str(cfg.get("model", ""))
        ).strip()
        self.endpoint = (
            endpoint
            or os.environ.get("RED_AI_LLM_ENDPOINT")
            or str(cfg.get("endpoint", ""))
        ).strip()
        self.api_key = (
            api_key
            or os.environ.get("RED_AI_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or str(cfg.get("api_key", ""))
        ).strip()
        self.enabled = bool(cfg.get("enabled", False)) or self.provider in {"ollama", "openai_compatible", "openai"}
        self.timeout_sec = float(cfg.get("timeout_sec", timeout_sec))
        self.transport = transport

    def is_configured(self) -> bool:
        if self.provider in {"disabled", "off", "none"}:
            return False
        if self.transport is not None:
            return True
        if self.provider in {"ollama", "openai_compatible", "openai"} and bool(self.model or self.endpoint or self.api_key):
            return True
        return bool(self.enabled and (self.model or self.endpoint))

    def _resolve_endpoint_and_payload(self, prompt: str, scene: SceneUnderstandingEngine, context: ConversationContextManager) -> tuple[str, Dict[str, Any], Dict[str, str]]:
        system_msg = (
            "You are RED AI Stage-9 Blender 5.1 Planner. Output ONLY raw JSON matching this schema:\n"
            "{\n"
            '  "user_intent": "<intent>",\n'
            '  "target_objects": ["<object_name>"],\n'
            '  "operations": [{"action": "<allowed_action>", "params": {...}, "effect": "<short_desc>"}],\n'
            '  "constraints": {},\n'
            '  "exclusions": [],\n'
            '  "needs_clarification": false,\n'
            '  "clarification_question": null\n'
            "}\n"
            f"Allowed actions ONLY: {', '.join(sorted(ACTION_SPECS.keys()))}.\n"
            "NEVER emit Python code, eval, shell commands, or arbitrary paths."
        )
        user_msg = json.dumps(
            {
                "prompt": prompt,
                "scene": scene.to_summary(),
                "context": {
                    "target_object": context.target_object,
                    "created_objects": context.created_objects[-10:],
                    "last_material": context.last_material,
                    "constraints": context.constraints,
                },
            },
            ensure_ascii=False,
        )
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.provider == "ollama":
            url = self.endpoint or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
            payload = {
                "model": self.model or "llama3.1",
                "stream": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            }
            return url, payload, headers

        url = self.endpoint or "https://api.openai.com/v1/chat/completions"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model or "gpt-4o-mini",
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        return url, payload, headers

    def _call_provider(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> str:
        if self.transport is not None:
            return self.transport(url, payload, headers, self.timeout_sec)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        # Support Ollama (/api/chat) and OpenAI-compatible (/v1/chat/completions)
        if isinstance(body, dict):
            msg = body.get("message")
            if isinstance(msg, dict) and "content" in msg:
                return str(msg["content"])
            choices = body.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0] or {}
                c_msg = first.get("message") or {}
                if isinstance(c_msg, dict) and "content" in c_msg:
                    return str(c_msg["content"])
            if "content" in body:
                return str(body["content"])
        return json.dumps(body)

    def try_plan(
        self,
        prompt: str,
        scene: SceneUnderstandingEngine,
        context: ConversationContextManager,
        parsed: ParsedIntent,
        *,
        allowed_roots: List[Path],
        confirm_destructive: bool = False,
    ) -> Optional[TaskPlan]:
        """Attempt structured JSON planning through the configured LLM; return None cleanly on failure."""
        if not self.is_configured():
            return None
        try:
            url, payload, headers = self._resolve_endpoint_and_payload(prompt, scene, context)
            raw_reply = self._call_provider(url, payload, headers)
            data = _extract_json_object(raw_reply)
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError):
            return None

        if bool(data.get("needs_clarification")) and data.get("clarification_question"):
            return TaskPlan(
                user_intent=str(data.get("user_intent", parsed.primary_intent)),
                target_objects=[],
                steps=[],
                dependencies={},
                constraints=dict(parsed.constraints),
                exclusions=sorted(parsed.exclusions),
                risks=[],
                validation_requirements=["llm_schema_check"],
                expected_results=[],
                needs_clarification=True,
                clarification_question=str(data["clarification_question"]),
                clarification_reason="llm_clarification",
            )

        raw_ops = data.get("operations")
        if not isinstance(raw_ops, list) or not raw_ops:
            return None

        merged_exclusions = set(parsed.exclusions)
        for ex in data.get("exclusions") or []:
            if isinstance(ex, str) and ex.strip():
                merged_exclusions.add(ex.strip().lower())

        validated_raw: List[Dict[str, Any]] = []
        blocked_destructive: List[Dict[str, Any]] = []
        req_conf = False
        try:
            for item in raw_ops:
                if not isinstance(item, dict) or not item.get("action"):
                    return None
                action = str(item["action"]).strip()
                params = dict(item.get("params") or {})
                if action in {"delete_object", "clear_scene"} and not confirm_destructive:
                    req_conf = True
                    blocked_destructive.append({"action": action, "params": params})
                    continue
                v = validate_blender_operation(
                    {"action": action, "params": params},
                    allowed_roots=allowed_roots,
                    confirm_destructive=confirm_destructive,
                )
                validated_raw.append(
                    {
                        "action": v["action"],
                        "params": v["params"],
                        "effect": str(item.get("effect") or f"Execute {v['action']}"),
                    }
                )
        except (ValidationError, SecurityError, ValueError, TypeError):
            # Reject unvalidated / unsafe / hallucinated LLM ops cleanly and fall back
            return None

        ordered = DependencyResolver.resolve(validated_raw, exclusions=merged_exclusions)
        if not ordered and not req_conf:
            return None
        deps = {s.step_id: list(s.depends_on) for s in ordered}
        targets = [str(t) for t in (data.get("target_objects") or []) if isinstance(t, str) and t.strip()]
        return TaskPlan(
            user_intent=str(data.get("user_intent") or parsed.primary_intent),
            target_objects=targets,
            steps=ordered,
            dependencies=deps,
            constraints={**parsed.constraints, **(data.get("constraints") if isinstance(data.get("constraints"), dict) else {})},
            exclusions=sorted(merged_exclusions),
            risks=[f"Deletes object without undo guarantee ({op['action']})" for op in blocked_destructive],
            validation_requirements=["allowlist_check", "path_containment", "numeric_bounds", "dependency_order"],
            expected_results=[s.expected_effect for s in ordered if s.expected_effect],
            requires_confirmation=req_conf and not confirm_destructive,
            pending_destructive_operations=blocked_destructive,
        )


class BlenderIntelligence:
    """Stage 9 autonomous natural-language Blender 5.1 planner, scene analyzer, and execution feedback coordinator."""

    def __init__(self, core: Any):
        self.core = core
        self.nlu = IntentUnderstandingEngine()
        self.context = ConversationContextManager()
        self.scene_engine = SceneUnderstandingEngine()
        self.task_planner = TaskPlanningEngine(core)
        self.llm_provider = LLMBridgeProvider(core)
        self.last_provider_used: str = "deterministic_nlu"

    def update_scene_snapshot(self, payload: Dict[str, Any]) -> SceneUnderstandingEngine:
        """Ingest a Blender `inspect_scene` payload into live scene understanding and memory."""
        self.scene_engine = SceneUnderstandingEngine.from_inspect_payload(payload)
        self.context.sync_from_scene(self.scene_engine)
        return self.scene_engine

    def refresh_scene(self, probe_live_bridge: bool = True) -> SceneUnderstandingEngine:
        """Query the live Blender bridge if reachable; otherwise use cached session scene memory."""
        if probe_live_bridge and hasattr(self.core, "blender_controller"):
            ctrl = self.core.blender_controller
            try:
                if ctrl.client.ping(connect_timeout=0.2) is not None:
                    payload = ctrl.inspect_scene()
                    return self.update_scene_snapshot(payload)
            except Exception:
                pass
        if self.scene_engine.source == "live" and self.scene_engine.objects:
            self.scene_engine.source = "context"
        return self.scene_engine

    def plan(
        self,
        prompt: str,
        asset_path: Optional[Path | str] = None,
        target_object: Optional[str] = None,
        confirm_destructive: bool = False,
        scene_payload: Optional[Dict[str, Any]] = None,
        probe_live_bridge: bool = True,
        use_llm: bool = True,
    ) -> TaskPlan:
        """Analyze prompt + scene + conversation memory into a validated Stage-9 TaskPlan."""
        if scene_payload is not None:
            scene = self.update_scene_snapshot(scene_payload)
        else:
            scene = self.refresh_scene(probe_live_bridge=probe_live_bridge)

        parsed = self.nlu.parse(prompt or "")

        allowed_roots = [
            self.core.config.path("workspace"),
            self.core.config.path("exports_dir"),
            self.core.config.path("output_dir"),
        ]

        llm_plan: Optional[TaskPlan] = None
        if use_llm and self.llm_provider.is_configured():
            llm_plan = self.llm_provider.try_plan(
                prompt or "",
                scene,
                self.context,
                parsed,
                allowed_roots=allowed_roots,
                confirm_destructive=confirm_destructive,
            )

        if llm_plan is not None:
            task_plan = llm_plan
            self.last_provider_used = f"llm:{self.llm_provider.provider}"
        else:
            task_plan = self.task_planner.build_plan(
                parsed,
                scene,
                self.context,
                asset_path=asset_path,
                target_object=target_object,
                confirm_destructive=confirm_destructive,
            )
            self.last_provider_used = "deterministic_nlu"

        self.context.last_plan = task_plan.to_dict()
        return task_plan

    def translate(
        self,
        prompt: str,
        asset_path: Optional[Path | str] = None,
        target_object: Optional[str] = None,
        confirm_destructive: bool = False,
        scene_payload: Optional[Dict[str, Any]] = None,
        probe_live_bridge: bool = True,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Translate a natural-language prompt into structured Stage-9 operations (Stage-8 compatible)."""
        task_plan = self.plan(
            prompt=prompt,
            asset_path=asset_path,
            target_object=target_object,
            confirm_destructive=confirm_destructive,
            scene_payload=scene_payload,
            probe_live_bridge=probe_live_bridge,
            use_llm=use_llm,
        )
        plan_dict = task_plan.to_dict()
        return {
            "prompt": prompt,
            "target_blender_version": self.core.config.get("blender.target_version", "5.1"),
            "operations": task_plan.operations,
            "requires_confirmation": task_plan.requires_confirmation,
            "pending_destructive_operations": task_plan.pending_destructive_operations,
            # Stage-9 fields
            "user_intent": task_plan.user_intent,
            "target_objects": task_plan.target_objects,
            "steps": plan_dict["steps"],
            "execution_order": plan_dict["execution_order"],
            "dependencies": task_plan.dependencies,
            "constraints": task_plan.constraints,
            "exclusions": task_plan.exclusions,
            "risks": task_plan.risks,
            "validation_requirements": task_plan.validation_requirements,
            "expected_results": task_plan.expected_results,
            "needs_clarification": task_plan.needs_clarification,
            "clarification_question": task_plan.clarification_question,
            "clarification_reason": task_plan.clarification_reason,
            "scene_summary": self.scene_engine.to_summary(),
            "planner_provider": self.last_provider_used,
            "task_plan": plan_dict,
        }

    def execute_command(
        self,
        prompt: str,
        asset_path: Optional[Path | str] = None,
        target_object: Optional[str] = None,
        confirm_destructive: bool = False,
        scene_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Plan and execute a Blender command end-to-end with post-step verification and bounded self-correction."""
        task_plan = self.plan(
            prompt=prompt,
            asset_path=asset_path,
            target_object=target_object,
            confirm_destructive=confirm_destructive,
            scene_payload=scene_payload,
            probe_live_bridge=True,
        )
        exec_res = ExecutionFeedbackEngine.execute(
            task_plan,
            self.core.blender_controller,
            self.context,
            confirm_destructive=confirm_destructive,
            local_mesh_path=asset_path,
        )
        return {
            "plan": self._task_plan_to_response(prompt, task_plan),
            "execution": exec_res,
        }

    def _task_plan_to_response(self, prompt: str, task_plan: TaskPlan) -> Dict[str, Any]:
        plan_dict = task_plan.to_dict()
        return {
            "prompt": prompt,
            "target_blender_version": self.core.config.get("blender.target_version", "5.1"),
            "operations": task_plan.operations,
            "requires_confirmation": task_plan.requires_confirmation,
            "pending_destructive_operations": task_plan.pending_destructive_operations,
            **plan_dict,
            "scene_summary": self.scene_engine.to_summary(),
            "planner_provider": self.last_provider_used,
            "task_plan": plan_dict,
        }

    def save_instruction_bundle(self, plan: Dict[str, Any], filename: str = "blender_ops_bundle.json") -> Path:
        """Persist validated Blender operations locally as an executable instruction bundle."""
        bundle_dir = self.core.config.path("exports_dir") / "Blender"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self.core.files.sanitize_filename(Path(filename).stem, fallback="blender_ops_bundle") + ".json"
        out_path = self.core.files.ensure_safe_path(bundle_dir / safe_name, extra_roots=[bundle_dir])
        out_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return out_path
