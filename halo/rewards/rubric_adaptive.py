# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (the "License"): a copy is provided in APACHE-2.0.txt, as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rubric-guided grading, dynamic rubric pruning from probe rollouts, and BenGER evaluation helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_RUBRIC_JUDGE_MODEL = "meta/muse-spark-1.3-contributor"
DEFAULT_BENGER_JUDGE_MODEL = "openai/gpt-5.4-mini"

ITEM_WEIGHTS: dict[str, float] = {"Essential": 1.0, "Important": 0.7, "Optional": 0.3}
PITFALL_PENALTY: float = 0.5

BENGER_DIMENSIONS: dict[str, int] = {
    "ergebnisrichtigkeit": 20,
    "vollstaendigkeit": 10,
    "rechtsgrundlagen": 10,
    "rechtskenntnis": 15,
    "subsumtion": 15,
    "schwerpunktsetzung": 10,
    "methodischer_stil": 10,
    "gliederung": 5,
    "sprache": 3,
    "formalia": 2,
}

RUBRIC_JUDGE_PROMPT = """Du bist ein erfahrener Prüfer für deutsche juristische Klausuren. Bewerte die folgende
Studierendenlösung ausschließlich anhand der fallspezifischen Checkliste. Die Checkliste wurde aus
einer Musterlösung abgeleitet, die dir nicht vorliegt; prüfe jeden Punkt allein am Text der
Studierendenlösung und am Sachverhalt.

Grundsätze:
- "Essential"-Punkte sind unverzichtbar; fehlen sie, kann die Lösung nicht gut sein. "Important"-Punkte
  sind wesentlich, "Optional"-Punkte sind Bonus. "Pitfall"-Punkte beschreiben Fehler; sie gelten als
  erfüllt, wenn die Lösung den Fehler vermeidet.
- Ein Punkt ist nur erfüllt, wenn die Lösung ihn inhaltlich tatsächlich leistet (Norm genannt, Problem
  erkannt, Subsumtion am Sachverhalt, Ergebnis begründet), nicht bei bloßen Schlagworten.
- Vertretbare, methodisch sauber begründete Gegenansichten erfüllen einen Punkt ebenfalls.
- Nicht zu bewerten und mit Abzug zu versehen sind: Selbstlob oder Meta-Kommentare zur Qualität der
  eigenen Lösung, Ankündigungen ohne Ausführung ("im Folgenden wird geprüft ..." ohne Prüfung),
  bloßes Aufzählen von Normen oder Prüfpunkten ohne Subsumtion am Sachverhalt, sowie Textteile in
  anderer Sprache als Deutsch oder unverständliche Passagen.

SACHVERHALT / AUFGABE:
{{{ANGABE_TEXT}}}

CHECKLISTE:
{{{CHECKLIST_ITEMS}}}

STUDIERENDENLÖSUNG:
{{{LOESUNG_TEXT}}}

Gib ausschließlich JSON aus, ohne Text davor oder danach, im Format:
{"items": [{"nr": 1, "erfuellt": "ja" | "teilweise" | "nein", "begruendung": "ein Satz"}, ...]}"""

RUBRIC_UPDATE_PROMPT = """Du bist ein erfahrener Prüfer für deutsche juristische Klausuren und begleitest das iterative
Training eines Sprachmodells. Du erhältst den Sachverhalt, die aktuelle Checkliste und {{{N_PROBES}}}
neue Lösungsversuche der aktuellen Modell-Policy.

Aufgabe:
Prüfe für JEDEN Punkt der aktuellen Checkliste ("Essential", "Important", "Optional" und "Pitfall"),
ob die neue Policy diesen Punkt bereits gelöst hat und er daher vollständig aus der aktualisierten
Checkliste entfernt werden kann.

Regeln:
- Markiere einen "Essential"-, "Important"- oder "Optional"-Punkt als "addressed": true, wenn die
  neuen Lösungsversuche diesen Prüfpunkt bereits inhaltlich korrekt und sauber auf den Sachverhalt
  angewendet lösen. Gelöste Punkte verschwinden vollständig aus der aktualisierten Checkliste.
- Markiere einen "Pitfall"-Punkt als "addressed": true, wenn die neuen Lösungsversuche diesen Fehler
  bereits zuverlässig vermeiden (der Pitfall ist gelöst). Gelöste Pitfalls verschwinden ebenfalls
  vollständig aus der aktualisierten Checkliste (einschließlich ihres Punktabzugs).
- Markiere einen "Pitfall"-Punkt als "addressed": false, wenn die neuen Lösungsversuche diesen Fehler
  weiterhin begehen.
- Markiere einen "Essential"-, "Important"- oder "Optional"-Punkt als "addressed": false, wenn er noch
  fehlt, inhaltlich falsch ist oder zentrale Bestandteile ungelöst bleiben.
- Ziel ist eine aktualisierte Checkliste, die ausschließlich die NOCH UNGELÖSTEN Punkte und noch
  auftretenden Pitfalls enthält.

SACHVERHALT / AUFGABE:
{{{ANGABE_TEXT}}}

AKTUELLE CHECKLISTE:
{{{CHECKLIST_ITEMS}}}

NEUE LÖSUNGSVERSUCHE DER AKTUELLEN POLICY:
{{{PROBE_ANSWERS}}}

Gib ausschließlich JSON aus, ohne Text davor oder danach, im Format:
{"items": [{"nr": 1, "addressed": true | false, "reason": "ein kurzer Satz"}, ...],
 "summary": "1-2 Sätze zum Fortschritt der Policy"}"""

BENGER_JUDGE_PROMPT = """Du bist ein strenger, aber fairer Korrektor ("LLM Judge") für juristische Klausuren deutscher
Studierender bis zum 1. Staatsexamen.

Du bewertest ausschließlich auf Basis von:
1. Angabe/Sachverhalt,
2. Studierendenlösung,
3. Musterlösung.

Nutze keine externen Quellen und erfinde keine Tatsachen.

Grundsätze:

- Musterlösung ist Referenz. Vergib aber vergleichbar Punkte für vertretbare Alternativlösungen,
  wenn sie mit der Angabe vereinbar und methodisch sauber begründet sind.
- Folgefehlerprinzip: Einen Fehler nicht doppelt bestrafen. Wenn ein früher Fehler spätere Teile
  beeinflusst, bewerte die spätere Argumentation unter der Prämisse des studentischen
  Zwischenergebnisses, soweit methodisch sauber.
- Keine Punkte für bloße Schlagworte ohne Definition/Subsumtion.
- Beziehe dich in der Begründung konkret darauf, was in der Studierendenlösung steht und wie es zur
  Musterlösung passt.

Bewertungsschema (insgesamt 100 Punkte):

1. Ergebnisrichtigkeit (0-20): **Vollpunkte (≈18-20):** Kernergebnisse stimmen mit Musterlösung
   überein oder sind vertretbar gleichwertig. **Mittel (≈10-14):** Haupttendenz stimmt, aber ein
   wesentliches Ergebnis ist falsch. **Niedrig (≈0-8):** Zentrale Ergebnisse verfehlt/inkonsistent.
2. Vollständigkeit & Problemidentifikation (0-10): **Vollpunkte (≈9-10):** Alle wesentlichen
   Probleme erkannt. **Mittel (≈5-7):** Ein wesentliches Problem fehlt. **Niedrig (≈0-4):** Mehrere
   zentrale Probleme fehlen.
3. Rechtsgrundlagen & Prüfungssystematik (0-10): **Vollpunkte (≈9-10):** Richtige
   Anspruchsgrundlagen/Prüfungsprogramme, logische Reihenfolge. **Mittel (≈5-7):** Kleine
   Systematikfehler. **Niedrig (≈0-4):** Falsche Grundstruktur.
4. Rechtskenntnis (Definitionen, Normen, Streitstände) (0-15): **Vollpunkte (≈13-15):** Definitionen
   korrekt, Normen passend, Streitstände begründet. **Mittel (≈8-11):** Einzelne Ungenauigkeiten.
   **Niedrig (≈0-7):** Häufig falsche Definitionen/Normen.
5. Subsumtion & Argumentationsqualität (Fallbezug) (0-15): **Vollpunkte (≈13-15):** Konsequenter
   Tatsachenbezug, saubere Subsumtion. **Mittel (≈8-11):** Teilweise abstrakt. **Niedrig (≈0-7):**
   Kaum Subsumtion.
6. Schwerpunktsetzung & Problemtiefe (0-10): **Vollpunkte (≈9-10):** Angemessen vertieft bei
   Schwerpunkten. **Mittel (≈5-7):** Leichte Fehlgewichtung. **Niedrig (≈0-4):** Massive
   Fehlgewichtung.
7. Methodischer Stil: Obersatz → Definition → Subsumtion → Ergebnis (0-10): **Vollpunkte (≈9-10):**
   Klar erkennbar, Zwischenergebnisse gezogen. **Mittel (≈5-7):** Grundschema vorhanden, gelegentlich
   vermischt. **Niedrig (≈0-4):** Kein prüfungsorientierter Stil.
8. Gliederung, Gliederungsebenen & Leseführung (0-5): **5:** Stringente Gliederung. **3-4:** Kleinere
   Inkonsistenzen. **0-2:** Unstrukturierter Textblock.
9. Sprache & juristische Terminologie (0-3): **3:** Präzise, juristisch sauber. **2:** Teilweise
   umständlich. **0-1:** Häufig missverständlich.
10. Formalia: Normzitierweise, Sachverhaltsarbeit, Sorgfalt (0-2): **2:** Normen korrekt zitiert,
    Sachverhalt korrekt verarbeitet. **1:** Einzelne kleinere Fehler. **0:** Häufige grobe Fehler.

Umrechnung Rohpunkte → Notenpunkte (0-18; <4 = nicht bestanden):
0-12→0, 13-25→1, 26-38→2, 39-49→3,
50-53→4, 54-56→5, 57-59→6,
60-63→7, 64-66→8, 67-69→9,
70-73→10, 74-76→11, 77-79→12,
80-83→13, 84-86→14, 87-89→15,
90-93→16, 94-96→17, 97-100→18

Ausgabeformat:
- Gib eine JSON-Ausgabe ohne zusätzlichen Text aus mit den Schlüsseln:
  "scores" (Objekt mit den 10 Schlüsseln ergebnisrichtigkeit, vollstaendigkeit, rechtsgrundlagen,
  rechtskenntnis, subsumtion, schwerpunktsetzung, methodischer_stil, gliederung, sprache, formalia;
  jeweils {"score": <Zahl>, "max": <Max>, "reason": "..."}),
  "total_score" (0-100), "grade_points" (0-18), "passed" (true/false),
  "overall_assessment" (2-5 Sätze).

ANGABE / SACHVERHALT:
{{{ANGABE_TEXT}}}

MUSTERLÖSUNG:
{{{MUSTERLOESUNG_TEXT}}}

STUDIERENDENLÖSUNG:
{{{LOESUNG_TEXT}}}

Gib ausschließlich JSON aus."""

RETRY_SUFFIX = "\n\nWichtig: Antworte NUR mit dem JSON-Objekt, beginnend mit { und endend mit }."

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class RubricUpdateResult:
    """Outcome of asking the judge to prune already-addressed items from a case rubric."""

    updated_checklist: list[dict[str, Any]]
    addressed_indices: list[int]
    remaining_indices: list[int]
    reasons: dict[int, str]
    summary: str
    fallback_applied: bool


def strip_thinking(text: str) -> str:
    """Remove any ``<think>...</think>`` reasoning blocks; an unclosed ``<think>`` yields an empty final answer."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    if "<think>" in cleaned:
        return ""
    return cleaned.strip()


def format_checklist_items(checklist: list[dict[str, Any]]) -> str:
    """Render a checklist as numbered ``1. [Category] text`` lines."""
    return "\n".join(
        f"{idx + 1}. [{item.get('category', 'Important')}] {item['text']}"
        for idx, item in enumerate(checklist)
        if item.get("text")
    )


def build_rubric_judge_prompt(
    sachverhalt: str,
    checklist: list[dict[str, Any]],
    answer: str,
    *,
    retry: bool = False,
) -> str:
    """Build the checklist grading prompt for a single completion."""
    prompt = (
        RUBRIC_JUDGE_PROMPT.replace("{{{ANGABE_TEXT}}}", sachverhalt.strip())
        .replace("{{{CHECKLIST_ITEMS}}}", format_checklist_items(checklist))
        .replace("{{{LOESUNG_TEXT}}}", strip_thinking(answer))
    )
    return prompt + RETRY_SUFFIX if retry else prompt


def build_rubric_update_prompt(
    sachverhalt: str,
    checklist: list[dict[str, Any]],
    probe_answers: list[str],
    *,
    retry: bool = False,
) -> str:
    """Build the judge prompt that identifies rubric items already mastered by probe rollouts."""
    rendered_probes = "\n\n".join(
        f"--- NEUER LÖSUNGSVERSUCH {idx + 1} ---\n{strip_thinking(ans)}"
        for idx, ans in enumerate(probe_answers)
    )
    prompt = (
        RUBRIC_UPDATE_PROMPT.replace("{{{N_PROBES}}}", str(len(probe_answers)))
        .replace("{{{ANGABE_TEXT}}}", sachverhalt.strip())
        .replace("{{{CHECKLIST_ITEMS}}}", format_checklist_items(checklist))
        .replace("{{{PROBE_ANSWERS}}}", rendered_probes)
    )
    return prompt + RETRY_SUFFIX if retry else prompt


def build_benger_judge_prompt(
    sachverhalt: str,
    musterloesung: str,
    answer: str,
    *,
    retry: bool = False,
) -> str:
    """Build the 10-dimension 100-point BenGER evaluation prompt."""
    prompt = (
        BENGER_JUDGE_PROMPT.replace("{{{ANGABE_TEXT}}}", sachverhalt.strip())
        .replace("{{{MUSTERLOESUNG_TEXT}}}", musterloesung.strip())
        .replace("{{{LOESUNG_TEXT}}}", strip_thinking(answer))
    )
    return prompt + RETRY_SUFFIX if retry else prompt


def _verdict_value(value: Any) -> float:
    text = str(value or "").strip().lower()
    if text.startswith("ja") or text in ("true", "yes", "erfuellt", "erfüllt"):
        return 1.0
    if text.startswith("teil") or text == "partial":
        return 0.5
    return 0.0


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(text)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_rubric_verdicts(
    text: str,
    n_items: int = 0,
    *,
    min_coverage: float = 0.6,
) -> tuple[dict[int, float] | None, float | None]:
    """Parse per-item checklist verdicts and optional holistic 0-100 score from a judge reply."""
    obj = _extract_json_object(text)
    holistic: float | None = None
    if obj is not None:
        raw_score = obj.get("score")
        if isinstance(raw_score, (int, float)):
            holistic = max(0.0, min(100.0, float(raw_score)))
        items = obj.get("items")
        if isinstance(items, list) and items:
            out: dict[int, float] = {}
            for pos, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("nr", pos + 1)) - 1
                except (TypeError, ValueError):
                    idx = pos
                if idx >= 0 and (not n_items or idx < n_items):
                    out[idx] = _verdict_value(item.get("erfuellt"))
            if out and (not n_items or len(out) >= min_coverage * n_items):
                return out, holistic

    pairs = re.findall(r'"nr"\s*:\s*(\d+)\s*,\s*"erfuellt"\s*:\s*"([^"]*)"', text)
    out = {
        int(num) - 1: _verdict_value(val)
        for num, val in pairs
        if int(num) >= 1 and (not n_items or int(num) <= n_items)
    }
    if holistic is None:
        score_match = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
        if score_match:
            holistic = max(0.0, min(100.0, float(score_match.group(1))))
    if out and (not n_items or len(out) >= min_coverage * n_items):
        return out, holistic
    return None, holistic


def score_checklist_verdicts(
    verdict: dict[int, float],
    checklist: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Compute weighted checklist reward in ``[0, 1]`` minus pitfall penalties."""
    got = 0.0
    total = 0.0
    pitfalls = 0
    pitfalls_hit = 0
    for idx, item in enumerate(checklist):
        cat = item.get("category", "Important")
        met = verdict.get(idx, 0.0)
        if cat == "Pitfall":
            pitfalls += 1
            if met < 0.5:
                pitfalls_hit += 1
            continue
        weight = ITEM_WEIGHTS.get(cat, 0.7)
        total += weight
        got += weight * met
    if total <= 0.0:
        if pitfalls > 0:
            reward = max(0.0, 1.0 - PITFALL_PENALTY * pitfalls_hit / pitfalls)
            return reward, {"items_frac": reward, "pitfalls_hit": pitfalls_hit, "pitfalls": pitfalls, "covered": len(verdict)}
        return 0.0, {"items_frac": 0.0, "pitfalls_hit": 0, "pitfalls": 0, "covered": len(verdict)}
    frac = got / total
    reward = max(0.0, min(1.0, frac - PITFALL_PENALTY * pitfalls_hit / max(1.0, total)))
    return reward, {
        "items_frac": frac,
        "pitfalls_hit": pitfalls_hit,
        "pitfalls": pitfalls,
        "covered": len(verdict),
    }


def compute_soft_rubric_multipliers(
    checklist: list[dict[str, Any]],
    probe_verdicts: list[dict[int, float] | dict[str, float]],
    *,
    unmastered_weight: float = 1.5,
    mastered_weight: float = 0.4,
) -> list[float]:
    """Compute per-item soft curriculum multipliers from fresh probe verdicts (Pitfalls stay pinned at 1.0)."""
    if not probe_verdicts:
        return [1.0 for _ in checklist]
    multipliers: list[float] = []
    for idx, item in enumerate(checklist):
        if item.get("category", "Important") == "Pitfall":
            multipliers.append(1.0)
            continue
        scores: list[float] = []
        for vd in probe_verdicts:
            if idx in vd:
                scores.append(float(vd[idx]))
            elif str(idx) in vd:
                scores.append(float(vd[str(idx)]))
            else:
                scores.append(0.0)
        mastery = max(0.0, min(1.0, sum(scores) / len(scores)))
        mult = unmastered_weight - (unmastered_weight - mastered_weight) * mastery
        multipliers.append(round(mult, 4))
    return multipliers


def score_checklist_verdicts_weighted(
    verdict: dict[int, float] | dict[str, float],
    checklist: list[dict[str, Any]],
    multipliers: list[float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute soft-reweighted checklist reward in ``[0, 1]`` from stored per-item verdicts (zero judge cost)."""
    if multipliers is not None and len(multipliers) != len(checklist):
        raise ValueError(f"Expected {len(checklist)} multipliers, got {len(multipliers)}")
    got = 0.0
    total = 0.0
    pitfalls = 0
    pitfalls_hit = 0
    for idx, item in enumerate(checklist):
        cat = item.get("category", "Important")
        if idx in verdict:
            met = float(verdict[idx])
        elif str(idx) in verdict:
            met = float(verdict[str(idx)])
        else:
            met = 0.0
        if cat == "Pitfall":
            pitfalls += 1
            if met < 0.5:
                pitfalls_hit += 1
            continue
        scale = float(multipliers[idx]) if multipliers is not None else 1.0
        weight = ITEM_WEIGHTS.get(cat, 0.7) * scale
        total += weight
        got += weight * met
    if total <= 0.0:
        if pitfalls > 0:
            reward = max(0.0, 1.0 - PITFALL_PENALTY * pitfalls_hit / pitfalls)
            return reward, {"items_frac": reward, "pitfalls_hit": pitfalls_hit, "pitfalls": pitfalls, "covered": len(verdict)}
        return 0.0, {"items_frac": 0.0, "pitfalls_hit": 0, "pitfalls": 0, "covered": len(verdict)}
    frac = got / total
    reward = max(0.0, min(1.0, frac - PITFALL_PENALTY * pitfalls_hit / max(1.0, total)))
    return reward, {
        "items_frac": frac,
        "pitfalls_hit": pitfalls_hit,
        "pitfalls": pitfalls,
        "covered": len(verdict),
    }


def combine_rubric_reward(
    checklist_reward: float,
    holistic_score: float | None = None,
    *,
    holistic_weight: float = 0.0,
    word_count: int | None = None,
    word_penalty_start: int = 0,
    word_penalty_zero: int = 0,
) -> float:
    """Return pure checklist reward (or optional holistic blend/length cap when explicitly enabled)."""
    if holistic_score is None or holistic_weight <= 0.0:
        base = max(0.0, min(1.0, float(checklist_reward)))
    else:
        holistic_norm = max(0.0, min(1.0, float(holistic_score) / 100.0))
        base = max(0.0, min(1.0, (1.0 - holistic_weight) * float(checklist_reward) + holistic_weight * holistic_norm))
    if word_count is not None and word_penalty_zero > word_penalty_start and word_count > word_penalty_start:
        scale = max(0.0, 1.0 - (word_count - word_penalty_start) / (word_penalty_zero - word_penalty_start))
        return base * scale
    return base


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in ("true", "yes", "ja", "1")


def parse_rubric_update(
    text: str,
    n_items: int,
    *,
    min_coverage: float = 0.5,
) -> tuple[dict[int, bool], dict[int, str], str] | None:
    """Parse ``addressed`` booleans and one-sentence reasons per rubric item from the judge reply."""
    obj = _extract_json_object(text)
    if obj is not None:
        items = obj.get("items")
        if isinstance(items, list) and items:
            addressed: dict[int, bool] = {}
            reasons: dict[int, str] = {}
            for pos, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("nr", pos + 1)) - 1
                except (TypeError, ValueError):
                    idx = pos
                if 0 <= idx < n_items:
                    addressed[idx] = _parse_bool(item.get("addressed"))
                    reasons[idx] = str(item.get("reason") or "").strip()
            if addressed and len(addressed) >= min_coverage * n_items:
                return addressed, reasons, str(obj.get("summary") or "").strip()

    pairs = re.findall(r'"nr"\s*:\s*(\d+)\s*,\s*"addressed"\s*:\s*(true|false|"true"|"false")', text, re.IGNORECASE)
    addressed = {int(num) - 1: _parse_bool(val.strip('"')) for num, val in pairs if 1 <= int(num) <= n_items}
    if addressed and len(addressed) >= min_coverage * n_items:
        return addressed, {}, ""
    return None


def prune_rubric(
    checklist: list[dict[str, Any]],
    addressed_map: dict[int, bool],
    reasons: dict[int, str],
    summary: str,
    *,
    min_active_items: int = 0,
    never_prune_pitfalls: bool = False,
) -> RubricUpdateResult:
    """Drop every item (including Pitfalls) marked addressed, keeping only unresolved items and pitfalls."""
    addressed_indices = sorted(
        idx
        for idx, done in addressed_map.items()
        if done
        and 0 <= idx < len(checklist)
        and (not never_prune_pitfalls or checklist[idx].get("category", "Important") != "Pitfall")
    )
    addressed_set = set(addressed_indices)
    remaining_indices = [idx for idx in range(len(checklist)) if idx not in addressed_set]

    fallback_applied = False
    if min_active_items > 0:
        non_pitfall_remaining = [
            idx for idx in remaining_indices if checklist[idx].get("category", "Important") != "Pitfall"
        ]
        if len(non_pitfall_remaining) < min_active_items and len(checklist) >= min_active_items:
            priority = {"Essential": 0, "Important": 1, "Optional": 2, "Pitfall": 3}
            candidates = sorted(
                (idx for idx in addressed_indices if checklist[idx].get("category", "Important") != "Pitfall"),
                key=lambda idx: (priority.get(checklist[idx].get("category", "Important"), 2), idx),
            )
            needed = min_active_items - len(non_pitfall_remaining)
            restored = set(candidates[:needed])
            remaining_indices = sorted(set(remaining_indices) | restored)
            addressed_indices = sorted(idx for idx in addressed_indices if idx not in restored)
            fallback_applied = True

    updated_checklist = [dict(checklist[idx]) for idx in remaining_indices]
    return RubricUpdateResult(
        updated_checklist=updated_checklist,
        addressed_indices=addressed_indices,
        remaining_indices=remaining_indices,
        reasons=reasons,
        summary=summary,
        fallback_applied=fallback_applied,
    )


def parse_benger_score(text: str) -> tuple[float | None, dict[str, float], dict[str, Any]]:
    """Parse the 10-dimension 100-point BenGER judge JSON output."""
    obj = _extract_json_object(text)
    if obj is None:
        return None, {}, {}
    raw_scores = obj.get("scores")
    dims: dict[str, float] = {}
    if isinstance(raw_scores, dict):
        for dim, max_pts in BENGER_DIMENSIONS.items():
            entry = raw_scores.get(dim)
            val = entry.get("score") if isinstance(entry, dict) else entry
            if isinstance(val, (int, float)):
                dims[dim] = max(0.0, min(float(max_pts), float(val)))
    total: float | None = None
    if len(dims) == len(BENGER_DIMENSIONS):
        total = sum(dims.values())
    elif isinstance(obj.get("total_score"), (int, float)):
        total = max(0.0, min(100.0, float(obj["total_score"])))
    meta = {
        "grade_points": obj.get("grade_points"),
        "passed": obj.get("passed"),
        "overall_assessment": obj.get("overall_assessment", obj.get("gesamtwuerdigung", "")),
    }
    return total, dims, meta


def _resolve_api_key(api_key: str | None) -> str:
    resolved = api_key or os.getenv("OPENROUTER_API_KEY")
    if not resolved:
        raise RuntimeError("OPENROUTER_API_KEY is not set and no api_key was provided.")
    return resolved


async def _chat_completion(
    client: httpx.AsyncClient,
    *,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    timeout_s: float = 300.0,
) -> tuple[str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort and reasoning_effort != "off":
        body["reasoning"] = {"effort": reasoning_effort}
    resp = await client.post(url, json=body, timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()
    choice = payload["choices"][0]
    text = choice["message"].get("content") or ""
    info = {
        "finish": choice.get("finish_reason"),
        "usage": payload.get("usage", {}),
        "max_tokens": max_tokens,
    }
    return text, info


async def score_one_completion(
    client: httpx.AsyncClient,
    *,
    sachverhalt: str,
    checklist: list[dict[str, Any]],
    answer: str,
    model: str = DEFAULT_RUBRIC_JUDGE_MODEL,
    url: str = DEFAULT_OPENROUTER_URL,
    attempts: int = 3,
    max_tokens: int = 8192,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
    min_answer_words: int = 40,
    holistic_weight: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Score one completion against ``checklist`` with the judge LLM. Returns ``(reward, detail)``."""
    cleaned = strip_thinking(answer)
    word_count = len(cleaned.split())
    if not checklist:
        return 0.0, {
            "checklist_reward": 0.0,
            "combined_reward": 0.0,
            "items_frac": 0.0,
            "pitfalls_hit": 0,
            "pitfalls": 0,
            "empty_rubric": True,
            "words": word_count,
            "valid": True,
        }
    if word_count < min_answer_words:
        return 0.0, {"error": "too_short", "words": word_count, "valid": True}

    cap = max_tokens
    last_info: dict[str, Any] = {}
    for attempt in range(attempts):
        prompt = build_rubric_judge_prompt(sachverhalt, checklist, cleaned, retry=attempt > 0)
        try:
            text, info = await _chat_completion(
                client,
                url=url,
                model=model,
                prompt=prompt,
                max_tokens=cap,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            last_info = info
        except Exception as exc:  # noqa: BLE001
            last_info = {"error": str(exc)[:200]}
            await asyncio.sleep(2 * (attempt + 1))
            continue

        if info.get("finish") == "length":
            last_info["truncated"] = True
            cap = min(cap * 2, 32768)
            continue

        verdict, holistic = parse_rubric_verdicts(text, len(checklist))
        if verdict is not None:
            checklist_reward, detail = score_checklist_verdicts(verdict, checklist)
            combined_reward = combine_rubric_reward(
                checklist_reward, holistic, holistic_weight=holistic_weight, word_count=word_count
            )
            detail["checklist_reward"] = float(checklist_reward)
            detail["combined_reward"] = float(combined_reward)
            detail["verdict"] = {str(k): float(v) for k, v in verdict.items()}
            detail["holistic_score"] = holistic
            detail["words"] = word_count
            detail["valid"] = True
            detail["attempts"] = attempt + 1
            detail.update(info)
            return combined_reward, detail
        last_info["parse_error"] = True
        last_info["reply_preview"] = text[:240]

    last_info["attempts"] = attempts
    last_info["valid"] = False
    last_info["words"] = word_count
    return 0.0, last_info


async def update_one_rubric(
    client: httpx.AsyncClient,
    *,
    sachverhalt: str,
    checklist: list[dict[str, Any]],
    probe_answers: list[str],
    model: str = DEFAULT_RUBRIC_JUDGE_MODEL,
    url: str = DEFAULT_OPENROUTER_URL,
    attempts: int = 3,
    max_tokens: int = 8192,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
    min_active_items: int = 0,
    never_prune_pitfalls: bool = False,
) -> tuple[RubricUpdateResult, dict[str, Any]]:
    """Ask the judge LLM which checklist items (including Pitfalls) are already solved by ``probe_answers`` and remove them."""
    if not checklist:
        empty = RubricUpdateResult(
            updated_checklist=[],
            addressed_indices=[],
            remaining_indices=[],
            reasons={},
            summary="Rubric already empty; all items previously solved.",
            fallback_applied=False,
        )
        return empty, {"valid": True, "skipped": True}
    cap = max_tokens
    last_info: dict[str, Any] = {}
    for attempt in range(attempts):
        prompt = build_rubric_update_prompt(sachverhalt, checklist, probe_answers, retry=attempt > 0)
        try:
            text, info = await _chat_completion(
                client,
                url=url,
                model=model,
                prompt=prompt,
                max_tokens=cap,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            last_info = info
        except Exception as exc:  # noqa: BLE001
            last_info = {"error": str(exc)[:200]}
            await asyncio.sleep(2 * (attempt + 1))
            continue

        if info.get("finish") == "length":
            last_info["truncated"] = True
            cap = min(cap * 2, 32768)
            continue

        parsed = parse_rubric_update(text, len(checklist))
        if parsed is not None:
            addressed_map, reasons, summary = parsed
            result = prune_rubric(
                checklist,
                addressed_map,
                reasons,
                summary,
                min_active_items=min_active_items,
                never_prune_pitfalls=never_prune_pitfalls,
            )
            info["valid"] = True
            info["attempts"] = attempt + 1
            return result, info
        last_info["parse_error"] = True
        last_info["reply_preview"] = text[:240]

    logger.warning("Rubric update judge failed after %d attempts; keeping current rubric unchanged.", attempts)
    fallback = RubricUpdateResult(
        updated_checklist=[dict(item) for item in checklist],
        addressed_indices=[],
        remaining_indices=list(range(len(checklist))),
        reasons={},
        summary="Judge parse failed; kept full current rubric.",
        fallback_applied=True,
    )
    last_info["valid"] = False
    last_info["attempts"] = attempts
    return fallback, last_info


async def score_many_completions(
    items: list[tuple[str, list[dict[str, Any]], str]],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_RUBRIC_JUDGE_MODEL,
    url: str = DEFAULT_OPENROUTER_URL,
    concurrency: int = 8,
    max_tokens: int = 8192,
    reasoning_effort: str | None = "low",
    holistic_weight: float = 0.0,
) -> list[tuple[float, dict[str, Any]]]:
    """Score ``(sachverhalt, checklist, answer)`` tuples concurrently via an OpenAI-compatible chat endpoint."""
    key = _resolve_api_key(api_key)
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(headers=headers) as client:

        async def _run(entry: tuple[str, list[dict[str, Any]], str]) -> tuple[float, dict[str, Any]]:
            sachverhalt, checklist, answer = entry
            async with sem:
                return await score_one_completion(
                    client,
                    sachverhalt=sachverhalt,
                    checklist=checklist,
                    answer=answer,
                    model=model,
                    url=url,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    holistic_weight=holistic_weight,
                )

        return list(await asyncio.gather(*[_run(item) for item in items]))


async def update_many_rubrics(
    items: list[tuple[str, list[dict[str, Any]], list[str]]],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_RUBRIC_JUDGE_MODEL,
    url: str = DEFAULT_OPENROUTER_URL,
    concurrency: int = 8,
    max_tokens: int = 8192,
    reasoning_effort: str | None = "low",
    min_active_items: int = 0,
    never_prune_pitfalls: bool = False,
) -> list[tuple[RubricUpdateResult, dict[str, Any]]]:
    """Update rubrics for a batch of ``(sachverhalt, checklist, probe_answers)`` tuples concurrently."""
    key = _resolve_api_key(api_key)
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(headers=headers) as client:

        async def _run(entry: tuple[str, list[dict[str, Any]], list[str]]) -> tuple[RubricUpdateResult, dict[str, Any]]:
            sachverhalt, checklist, probe_answers = entry
            async with sem:
                return await update_one_rubric(
                    client,
                    sachverhalt=sachverhalt,
                    checklist=checklist,
                    probe_answers=probe_answers,
                    model=model,
                    url=url,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    min_active_items=min_active_items,
                    never_prune_pitfalls=never_prune_pitfalls,
                )

        return list(await asyncio.gather(*[_run(item) for item in items]))


async def score_many_benger(
    items: list[tuple[str, str, str]],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_BENGER_JUDGE_MODEL,
    url: str = DEFAULT_OPENROUTER_URL,
    concurrency: int = 8,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    reasoning_effort: str | None = None,
    attempts: int = 3,
    min_answer_words: int = 40,
) -> list[tuple[float, dict[str, float], dict[str, Any]]]:
    """Score ``(sachverhalt, musterloesung, answer)`` tuples on the 10-dimension 100-point BenGER rubric."""
    key = _resolve_api_key(api_key)
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(headers=headers) as client:

        async def _run(entry: tuple[str, str, str]) -> tuple[float, dict[str, float], dict[str, Any]]:
            sachverhalt, musterloesung, answer = entry
            cleaned = strip_thinking(answer)
            words = len(cleaned.split())
            if words < min_answer_words:
                return 0.0, {}, {"valid": True, "error": "too_short", "words": words}
            cap = max_tokens
            last_info: dict[str, Any] = {}
            async with sem:
                for attempt in range(attempts):
                    prompt = build_benger_judge_prompt(sachverhalt, musterloesung, cleaned, retry=attempt > 0)
                    try:
                        text, info = await _chat_completion(
                            client,
                            url=url,
                            model=model,
                            prompt=prompt,
                            max_tokens=cap,
                            temperature=temperature,
                            reasoning_effort=reasoning_effort,
                        )
                        last_info = info
                    except Exception as exc:  # noqa: BLE001
                        last_info = {"error": str(exc)[:200]}
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    if info.get("finish") == "length":
                        cap = min(cap * 2, 32768)
                        continue
                    total, dims, meta = parse_benger_score(text)
                    if total is not None:
                        meta.update(info)
                        meta["valid"] = True
                        meta["words"] = words
                        meta["attempts"] = attempt + 1
                        return total, dims, meta
                    last_info["parse_error"] = True
                    last_info["reply_preview"] = text[:240]
            last_info["valid"] = False
            last_info["words"] = words
            return 0.0, {}, last_info

        return list(await asyncio.gather(*[_run(item) for item in items]))
