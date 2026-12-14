"""Deterministic Numeric Grounding, Privacy Veil, and CVM Resolution 20 Compliance Critic."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

_BRL_RE = re.compile(r"R\$\s*([-+]?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?|[-+]?\d+(?:[.,]\d{1,2})?)")
_PCT_RE = re.compile(r"([-+]?\d+(?:[.,]\d{1,2})?)\s*%")
_MULT_RE = re.compile(r"\b(\d+(?:[.,]\d{1,2})?)\s*x\b", re.IGNORECASE)
_LEAK_RE = re.compile(r"<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>", re.IGNORECASE)

# CVM Resolution 20: prohibit imperative execution advice / guaranteed return claims
_CVM_FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:compre\s+agora|venda\s+agora|venda\s+imediatamente|recomendo\s+comprar|recomendo\s+vender)\b", re.IGNORECASE),
    re.compile(r"\b(?:buy\s+now|sell\s+immediately|i\s+recommend\s+buying|i\s+recommend\s+selling|guaranteed\s+return)\b", re.IGNORECASE),
    re.compile(r"\b(?:retorno\s+garantido|lucro\s+garantido|ganho\s+certo)\b", re.IGNORECASE),
)

# Statutory Brazilian financial constants always permitted in educational explanations
_ALLOWED_STATUTORY_CONSTANTS: frozenset[float] = frozenset(
    {
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        12.0,
        15.0,
        18.0,
        20.0,
        24.0,
        30.0,
        35.0,
        36.0,
        48.0,
        50.0,
        60.0,
        70.0,
        75.0,
        80.0,
        85.0,
        90.0,
        95.0,
        100.0,
        252.0,
        365.0,
        1000.0,
        6015.0,
        20000.0,
        35000.0,
        0.005,
    }
)


@dataclass(slots=True)
class CriticViolation:
    code: str
    severity: str  # "error" | "warning"
    detail: str


@dataclass(slots=True)
class CriticReport:
    score: int
    passed: bool
    violations: list[CriticViolation] = field(default_factory=list)
    numbers_checked: int = 0
    ungrounded_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "numbers_checked": self.numbers_checked,
            "ungrounded_numbers": list(self.ungrounded_numbers),
            "violations": [
                {"code": v.code, "severity": v.severity, "detail": v.detail} for v in self.violations
            ],
        }


def _parse_locale_float(raw: str) -> float | None:
    s = raw.strip().replace(" ", "")
    if not s:
        return None
    # Handle pt-BR 1.234,56 vs en-US 1,234.56
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts[-1]) == 3 and len(parts) == 2 and len(parts[0]) <= 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3 and len(parts[0]) <= 3):
            s = s.replace(".", "")
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def collect_grounded_numbers(node: Any) -> set[float]:
    """Recursively collect every finite numeric value from a deterministic grounding packet."""
    found: set[float] = set(_ALLOWED_STATUTORY_CONSTANTS)

    def _walk(item: Any) -> None:
        if isinstance(item, bool):
            return
        if isinstance(item, (int, float)):
            f = float(item)
            if math.isfinite(f):
                found.add(f)
                found.add(abs(f))
                found.add(round(f, 1))
                found.add(round(f, 2))
                found.add(round(abs(f), 1))
                found.add(round(abs(f), 2))
        elif isinstance(item, dict):
            for v in item.values():
                _walk(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                _walk(v)
        elif isinstance(item, str):
            for pattern in (_BRL_RE, _PCT_RE, _MULT_RE):
                for m in pattern.finditer(item):
                    parsed = _parse_locale_float(m.group(1))
                    if parsed is not None:
                        found.add(parsed)
                        found.add(abs(parsed))

    _walk(node)
    return found


def _matches_grounded(value: float, allowed: set[float]) -> bool:
    for ref in allowed:
        tol = max(0.06, abs(ref) * 0.015)
        if abs(value - ref) <= tol or abs(abs(value) - abs(ref)) <= tol:
            return True
    return False


def audit_financial_text(
    text: str,
    grounding_packet: dict[str, Any],
    *,
    privacy_veil: bool = False,
) -> CriticReport:
    """Audit LLM-generated financial prose/JSON for numeric accuracy, Privacy Veil, and CVM Res. 20 compliance."""
    violations: list[CriticViolation] = []
    ungrounded: list[str] = []
    allowed = collect_grounded_numbers(grounding_packet)
    checked = 0

    if _LEAK_RE.search(text or ""):
        violations.append(
            CriticViolation(
                code="prompt_leak",
                severity="error",
                detail="Reasoning or template control token leaked into output.",
            )
        )

    for pat in _CVM_FORBIDDEN_PATTERNS:
        m = pat.search(text or "")
        if m:
            violations.append(
                CriticViolation(
                    code="cvm_res20_violation",
                    severity="error",
                    detail=f"Prohibited imperative trade advice phrase detected: '{m.group(0)}'.",
                )
            )

    # Check R$ amounts (and enforce Privacy Veil)
    for m in _BRL_RE.finditer(text or ""):
        token = m.group(0)
        parsed = _parse_locale_float(m.group(1))
        if parsed is None:
            continue
        checked += 1
        if privacy_veil:
            violations.append(
                CriticViolation(
                    code="privacy_veil_leak",
                    severity="error",
                    detail=f"Raw monetary value '{token}' emitted while Privacy Veil is active.",
                )
            )
            ungrounded.append(token)
            continue
        if not _matches_grounded(parsed, allowed):
            ungrounded.append(token)
            violations.append(
                CriticViolation(
                    code="ungrounded_number",
                    severity="error",
                    detail=f"Monetary figure '{token}' not found in deterministic grounding packet.",
                )
            )

    # Check percentages and multiples
    for regex, label in ((_PCT_RE, "Percentage"), (_MULT_RE, "Multiple")):
        for m in regex.finditer(text or ""):
            token = m.group(0)
            parsed = _parse_locale_float(m.group(1))
            if parsed is None:
                continue
            checked += 1
            if not _matches_grounded(parsed, allowed):
                ungrounded.append(token)
                violations.append(
                    CriticViolation(
                        code="ungrounded_number",
                        severity="error",
                        detail=f"{label} '{token}' not found in deterministic grounding packet.",
                    )
                )

    penalty = sum(25 if v.severity == "error" else 8 for v in violations)
    score = max(0, 100 - penalty)
    has_blocking = any(v.severity == "error" for v in violations)
    return CriticReport(
        score=score,
        passed=not has_blocking and score >= 80,
        violations=violations,
        numbers_checked=checked,
        ungrounded_numbers=ungrounded,
    )


def build_critic_repair_instruction(report: CriticReport, *, language: str = "pt") -> str:
    """Create a focused single-pass repair prompt listing exact critic violations to fix."""
    issues = "; ".join(f"[{v.code}] {v.detail}" for v in report.violations[:6])
    if language == "pt":
        return (
            "Corrija estritamente as violações abaixo usando APENAS os números exatos presentes no pacote de dados determinístico, "
            "sem recomendações imperativas de compra/venda (CVM Res. 20) e respeitando [PRIVACY_VEILED] se ativo: "
            f"{issues}"
        )
    return (
        "Strictly fix the violations below using ONLY exact numbers from the deterministic data packet, "
        "with zero imperative buy/sell commands (CVM Res. 20) and preserving [PRIVACY_VEILED] if active: "
        f"{issues}"
    )
