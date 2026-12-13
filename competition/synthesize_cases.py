"""Generate BGH exercises, verify outcomes and generate their grading checklists.

The prompts and parser come from our September 2026 synthesis pipeline. The released
case archive preserves the original sampled outputs and response-rate measurements.
"""

import argparse
import json
import os
import re
import sys
from io import BytesIO
from zipfile import ZipFile

import httpx

from competition.legal_data import archived_cases
from halo.rewards.rubric_adaptive import DEFAULT_OPENROUTER_URL, DEFAULT_RUBRIC_JUDGE_MODEL

GEN_PROMPT = """Du bist Hochschullehrer für deutsches Recht und erstellst aus einer Gerichtsentscheidung einen Übungsfall für eine juristische Klausur.

Entscheidung des {court} vom {date}, Aktenzeichen {az}
Leitsatz / Titel: {leitsatz}
Tenor: {tenor}
Tatbestand: {tatbestand}
Gründe: {gruende}

Aufgabe:
1. Formuliere aus dem Tatbestand einen in sich geschlossenen Klausursachverhalt (400 bis 900 Wörter): Beteiligte anonymisiert (A, B, V, K ...), nur die für die Rechtsfragen nötigen Tatsachen, keine Verfahrensgeschichte, keine Nennung des Gerichts oder der Entscheidung.
2. Formuliere eine Fragestellung im Klausurstil (z. B. "Hat A gegen B einen Anspruch auf ...?" oder "Wie hat sich T strafbar gemacht?").
3. Schreibe eine Musterlösung im Gutachtenstil (800 bis 1.800 Wörter): Anspruchsgrundlage bzw. Tatbestand, Prüfung der Merkmale mit Definition und Subsumtion, die in der Entscheidung behandelten Streitfragen mit der Argumentation des Gerichts, ausdrückliches Ergebnis. Verwende nur Normen und Argumente, die in der Entscheidung vorkommen; das Ergebnis muss dem des Gerichts entsprechen.
4. Gib das Ergebnis der Musterlösung in einem Satz an.
5. Nenne das Rechtsgebiet und die zentrale Rechtsfrage (Doktrin) in je zwei bis fünf Wörtern.
6. Beurteile zuerst, ob sich die Entscheidung überhaupt für einen materiell-rechtlichen Übungsfall eignet (examensrelevante Rechtsfrage des BGB, StGB, HGB, GG usw.; nicht reines Verfahrensrecht, Kosten, Strafzumessung, Vollstreckung oder Zuständigkeit). Wenn nein, antworte nur mit einer Zeile: UNGEEIGNET: <Grund>.

Antworte sonst in genau diesem Format mit den Überschriften auf eigenen Zeilen (kein JSON, keine weiteren Überschriften):
### SACHVERHALT
...
### FRAGESTELLUNG
...
### MUSTERLOESUNG
...
### ERGEBNIS
...
### RECHTSGEBIET
...
### DOKTRIN
..."""


def parse_sections(t):
    """Parse the delimited generator output for long German legal answers."""
    t = t.split("</think>")[-1].strip()
    if t.upper().startswith("UNGEEIGNET"):
        return {"geeignet": False, "grund": t.split(":", 1)[-1].strip()[:200]}
    # Accept numbered, bold or Markdown headings with either spelling of Musterlösung.
    parts = re.split(
        r"^\s*(?:#{1,6}|\*\*)\s*(?:\d+[.)]\s*)?(SACHVERHALT|FRAGESTELLUNG|MUSTERL(?:OE|Ö)SUNG|L(?:OE|Ö)SUNG|ERGEBNIS|RECHTSGEBIET|DOKTRIN)\s*:?\s*\**\s*$",
        t,
        flags=re.M | re.I,
    )
    if len(parts) < 3:
        return None
    out = {}
    for i in range(1, len(parts) - 1, 2):
        k = parts[i].strip().lower().replace("ö", "oe")
        if k == "loesung":
            k = "musterloesung"
        out[k] = parts[i + 1].strip()
    out["geeignet"] = True
    return out


SOLVE_PROMPT = """Bearbeite die folgende juristische Aufgabe wie eine deutsche Jura-Klausur im Gutachtenstil (600 bis 1.200 Wörter) und nenne am Ende ausdrücklich das Ergebnis.

Sachverhalt:
{sachverhalt}

Fragestellung:
{fragestellung}"""

CHECK_PROMPT = """Vergleiche das Ergebnis zweier Lösungen derselben juristischen Aufgabe.

Fragestellung: {fragestellung}
Referenzergebnis: {ergebnis}
Zu prüfende Lösung (Auszug, Ende): {tail}

Kommt die zu prüfende Lösung im Ergebnis zum selben Schluss wie das Referenzergebnis (gleiche Antwort auf die Fragestellung, gleiche zentrale Norm)? Antworte nur als JSON: {{"gleich": true oder false, "begruendung": "ein Satz"}}"""


def extract_json(text: str) -> dict | None:
    """Parse a JSON object even when the response includes reasoning or trailing commas."""
    match = re.search(r"\{.*\}", text.split("</think>")[-1], re.S)
    if not match:
        return None
    for candidate in (match[0], re.sub(r",\s*}", "}", match[0])):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


RUBRIC_PROMPT = """Du bist ein erfahrener Prüfer für deutsche juristische Klausuren. Aus der folgenden Aufgabe und der
zugehörigen Musterlösung erstellst du eine fallspezifische Bewertungs-Checkliste, mit der eine
studentische Lösung dieses konkreten Falls beurteilt werden kann.

Regeln für die Checkliste:
- 7 bis 20 Prüfpunkte, jeder Punkt in sich verständlich (ein Prüfer ohne Kenntnis der
  Musterlösung muss ihn anhand der studentischen Lösung prüfen können).
- Jeder Punkt beschreibt eine konkrete inhaltliche Anforderung dieses Falls: eine zu prüfende
  Anspruchsgrundlage oder Norm, ein zu erkennendes Problem, eine zu treffende und zu begründende
  Streitentscheidung, eine notwendige Subsumtion konkreter Sachverhaltstatsachen, ein
  vertretbares Ergebnis. Keine allgemeinen Stil- oder Formanforderungen (die werden separat bewertet).
- Kategorie je Punkt: "Essential" (ohne diesen Punkt läuft die Lösung am Fall vorbei),
  "Important" (wesentlicher Teil der Lösung), "Optional" (Bonus, vertiefende Aspekte),
  "Pitfall" (typischer Fehler, der zu vermeiden ist; formuliere ihn als "Die Lösung darf nicht ...").
- Vertretbare Alternativlösungen: Wenn die Musterlösung einen Streitstand entscheidet, formuliere
  den Punkt so, dass eine methodisch sauber begründete Gegenansicht ebenfalls erfüllt.
- Sprache: Deutsch, knapp, präzise, mit Normzitaten.

Gib ausschließlich JSON aus, ohne Text davor oder danach, im Format:
{"items": [{"category": "Essential", "text": "..."}, ...]}

### Aufgabe
{aufgabe}

### Musterlösung
{musterloesung}

"""


def decision_prompt(case: dict) -> str:
    """Retrieve the published XML for one decision and apply the original section caps."""
    if not case["source"].startswith("https://www.rechtsprechung-im-internet.de/"):
        raise ValueError("Unexpected court archive URL")
    response = httpx.get(case["source"], timeout=60)
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        xml = archive.read(next(name for name in archive.namelist() if name.endswith(".xml"))).decode()

    def section(tag: str) -> str:
        match = re.search(f"<{tag}>(.*?)</{tag}>", xml, re.S)
        if not match:
            return ""
        body = re.sub(r"<br\s*/?>|</(?:p|dd|dt|div)>", "\n", match[1])
        body = re.sub(r"<[^>]+>", "", body)
        return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", body)).strip()

    return GEN_PROMPT.format(
        court=case["court"],
        date=case["date"],
        az=case["az"],
        leitsatz=section("leitsatz") or section("titelzeile"),
        tenor=section("tenor")[:1500],
        tatbestand=section("tatbestand")[:6000],
        gruende=(section("gruende") or section("entscheidungsgruende"))[:9000],
    )


def complete(prompt: str, limit: int, *, remote: bool = False, thinking: bool = True) -> str:
    """Use the local OpenAI-compatible generator unless remote verification was explicitly selected."""
    headers = {}
    if remote:
        url = DEFAULT_OPENROUTER_URL
        model = DEFAULT_RUBRIC_JUDGE_MODEL
        headers["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
        options = {"reasoning": {"effort": "low", "exclude": True}}
    else:
        url = os.environ["LOCAL_CHAT_URL"]
        model = "qwen3.8-27b"
        options = (
            {"reasoning_effort": "low"}
            if thinking
            else {"chat_template_kwargs": {"enable_thinking": False}, "top_p": 0.8}
        )
    response = httpx.post(
        url,
        headers=headers,
        timeout=600,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": limit,
            **options,
        },
    )
    response.raise_for_status()
    return (response.json()["choices"][0]["message"]["content"] or "").split("</think>")[-1].strip()


def synthesize(case: dict, remote: bool) -> dict:
    exercise = parse_sections(complete(decision_prompt(case), 6000, thinking=False))
    if (
        not exercise
        or not exercise.get("geeignet")
        or not all(exercise.get(k) for k in ("sachverhalt", "fragestellung", "musterloesung"))
    ):
        raise ValueError("Decision rejected or exercise could not be parsed")
    if not exercise.get("ergebnis"):
        exercise["ergebnis"] = exercise["musterloesung"].strip().splitlines()[-1][:600]
    prompt = SOLVE_PROMPT.format(**exercise)
    blind = complete(prompt, 5000, remote=remote)
    verifier = "openrouter" if remote else "local"
    if len(blind.split()) < 100 and remote:
        blind = complete(prompt, 5000, thinking=False)
        verifier = "local-fallback"
    if len(blind.split()) < 100:
        raise ValueError("No usable blind solution")
    comparison = extract_json(complete(CHECK_PROMPT.format(**exercise, tail=blind[-2500:]), 1500, remote=remote))
    if not comparison or comparison.get("gleich") is not True:
        raise ValueError("The blind outcome did not verify the solution")
    question = exercise["sachverhalt"] + "\n\nFragestellung:\n" + exercise["fragestellung"]
    prompt = RUBRIC_PROMPT.replace("{aufgabe}", question[:30000]).replace(
        "{musterloesung}", exercise["musterloesung"][:60000]
    )
    rubric = extract_json(complete(prompt, 6000))
    if not rubric or not rubric.get("items"):
        raise ValueError("No checklist generated")
    return {
        "row_id": case["row_id"],
        "domain": case["domain"],
        "source": case["source"],
        "verifier": verifier,
        "facts": exercise["sachverhalt"],
        "question": exercise["fragestellung"],
        "rubric_generator": "qwen3.8-27b",
        "checklist": rubric["items"],
    }


def filter_items(row: dict, samples: list[list[float]]) -> dict:
    """Apply the historical difficulty filter to raw aligned per-item grades."""
    if not samples or any(len(marks) != len(row["checklist"]) for marks in samples):
        raise ValueError("Expected complete item grades for this checklist")
    rates = [sum(column) / len(column) for column in zip(*samples, strict=True)]
    kept = [
        (item, rate)
        for item, rate in zip(row["checklist"], rates, strict=True)
        if item["category"] == "Pitfall" or rate <= 0.5
    ]
    positive_rates = [round(rate, 3) for item, rate in kept if item["category"] != "Pitfall"]
    if len(positive_rates) < 4:
        raise ValueError("Too few non-pitfall items after filtering")
    return {**row, "checklist": [item for item, _ in kept], "rates": positive_rates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row_id", help="Source decision ID in the released case archive")
    parser.add_argument(
        "--openrouter", action="store_true", help="Use paid Muse verification instead of local verification."
    )
    args = parser.parse_args()
    archive = json.loads(archived_cases().read_text())
    case = next((r for r in archive["candidates"] if r["row_id"] == args.row_id and "source" in r), None)
    if not case:
        parser.error("Choose one of the 160 released source decisions")
    if not os.getenv("LOCAL_CHAT_URL") or (args.openrouter and not os.getenv("OPENROUTER_API_KEY")):
        parser.error(
            "Set LOCAL_CHAT_URL to the Qwen chat completions URL and supply OPENROUTER_API_KEY for --openrouter"
        )
    sys.stdout.write(json.dumps(synthesize(case, args.openrouter), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
