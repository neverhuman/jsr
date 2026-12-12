"""What the paper says in words must hold in the data, and Figure 1 outside the PDF must be current."""

import json
import re
import shutil
import subprocess

from tools import paper_data as pd
from tools.paper_data import publish, records, reported

DATA = pd.REPO / pd.DATA
PAPER = pd.REPO / "docs" / "paper"
REFRESH = "run `just paper-refresh`"

# Zero legacy models, zero third-party vendor benchmark tables, zero draft/stale phrasing
BANNED_LEGACY_RE = re.compile(
    r"\b(?:A1|H22ctl|h22ctl|D2|D2MR|D2e|D3MR[a-z]?|B0|F1|S_MR|multirate|Multirate|ternary|Ternary|"
    r"Picovoice|Cheetah|Redux|Photon|PRELIMINARY)\b|"
    r"not drawn|training continues|Where we trail|tab:reported|"
    r"(?<![\d.])(?:28\.2|0\.350)(?!\d)"
)


# v4.2.0 headline values (R9 + raw/versus/v420); a change in the receipts must be read and re-worded, not absorbed.
RANK42 = 7
SPEEDX42 = "1.08"
ENERGYPCT42 = "123"
SUMMARY42 = ("**Always-on live transcription on one CPU core: 27.3× real time · 0.378 J/audio-s · 160 ms · 60 MB INT8. "
             "Final: lowest clean WER among timed CPU recognizers at ≥14× (2.63% vs. Zipformer INT8 3.03% panel; 2.34% vs. 2.82% full DEV)**")


def _records():
    return {r["id"]: r for r in map(json.loads, (DATA / "records.jsonl").read_text().splitlines())}


def test_claims_made_in_words_hold_in_the_measured_rows():
    """Verify every headline claim in the prose and README holds quantitatively in the admitted rows."""
    rec = _records()
    # Final beats Zipformer on pooled WER, dev-other, and dev-clean (panel and full DEV), and still trails the best comparator overall
    assert rec["ColdHeadWer"]["raw"] < rec["ColdZipWer"]["raw"], "Isosyll final no longer beats Zipformer on pooled WER"
    assert rec["ColdHeadWerOther"]["raw"] < rec["ColdZipWerOther"]["raw"], "Isosyll final no longer beats Zipformer on dev-other"
    assert rec["FinPanelClean"]["raw"] < rec["FinPanelZipClean"]["raw"], "Isosyll final no longer beats Zipformer on panel dev-clean"
    assert rec["FinFullClean"]["raw"] < rec["FinFullZipClean"]["raw"], "Isosyll final no longer beats Zipformer on full-DEV dev-clean"
    # unselected C half: v4.1.0 live is not significantly different from Zipformer, v4.2.0 final is lower (abstract, results)
    assert rec["LookLiveCZipLo"]["raw"] < 0.0 < rec["LookLiveCZipHi"]["raw"], "v4.1.0 live vs Zipformer on C is no longer inconclusive; reword"
    assert rec["VsixTwoCZipHi"]["raw"] < 0.0 and rec["VsixTwoPanelZipHi"]["raw"] < 0.0, "v6.2.0 live is no longer lower than Zipformer; reword"
    assert rec["FinCZipHi"]["raw"] < 0.0, "final is no longer lower than Zipformer on C; reword"
    assert rec["FinCPrevHi"]["raw"] < 0.0 and rec["FinPanelPrevHi"]["raw"] < 0.0, "v4.2.0 final no longer beats v4.1.0 final; reword"
    assert rec["FinSBaseHi"]["raw"] < 0.0, "the gated beam-48 re-search no longer lowers S-half WER; reword"
    # the gate is reported as at its +5% CPU budget (R9 +5.0%; owner-locked when research put it at +5.8%): words must match R9
    assert abs(rec["FinGateCpuPct"]["raw"] - float(rec["FinGateBudgetPct"]["raw"])) < 0.5, "the gate is no longer at its CPU budget; reword"
    assert rec["ColdHeadWerGapBest"]["raw"] > 0.0, "Isosyll final no longer trails the lowest-WER comparator"
    # Live point claims checked whenever the standalone live cold row (14q) is admitted
    if "ColdLiveSpeed" in rec:
        assert rec["ColdHeadSpeedOverFast"]["raw"] > 1.8, "Isosyll live is no longer ~2x faster than Zipformer"
        # v4.1.0's 243 MiB live LM: live RSS is above Zipformer's, and the memory sentence must say so (no "less" claim)
        mem = rec["ColdMemorySentence"]["value"]
        assert rec["ColdLightRssOverHead"]["raw"] > 1.0 or ("% of matched streaming Zipformer INT8" in mem and "less than Zipformer" not in mem), mem
        assert rec["ColdLiveWatts"]["raw"] < rec["ColdZipWatts"]["raw"], "Isosyll live is no longer lower watts than Zipformer"
    # INT8 parity within pre-registered +-0.10 pp gate on full DEV
    assert abs(rec["RelIntEightDelta"]["raw"]) <= 0.10, "INT8 vs FP32 parity exceeded 0.10 pp"


def test_front_page_pairs_each_modes_speed_and_accuracy():
    rec = _records()
    if "ColdLiveSpeed" not in rec:
        return
    live = rec["ColdLiveSpeed"]["value"]
    live_wer = rec["ColdLiveWer"]["value"]
    final = rec["ColdHeadSpeed"]["value"]
    final_wer = rec["ColdHeadWer"]["value"]
    subtitle = rec["ColdSubtitle"]["value"]
    assert f"Live: {live}$\\times$ real time, {live_wer}\\% WER" in subtitle
    assert f"Final (commit pass at utterance ends): {final}$\\times$, {final_wer}\\% WER" in subtitle
    live_abs = rec["ColdAbstractLive"]["value"]
    final_abs = rec["ColdAbstractFinal"]["value"]
    assert f"Live decoding runs at {live}$\\times$" in live_abs and f"{live_wer}\\% pooled WER" in live_abs
    assert "active core energy per audio-second" in live_abs
    assert f"reference utterance boundaries, reaches {final_wer}\\% pooled WER at {final}$\\times$" in final_abs
    assert "64\\%" in rec["ColdAbstractZip"]["value"]
    assert rec["ColdAbstractMoreAcc"]["value"] == "Six of the 15 public recognisers we measured are more accurate than the final mode."


def test_no_legacy_models_or_reports_in_hero_readme_or_paper():
    """Figure 1, Table 1, evidence, systems.json, sections, README, and PDF hold ONLY v4.2.0 final and v4.1.0 live (earlier releases only as unplotted rows) + all 15 public comparators."""
    plotted = [ln.split(",") for ln in (DATA / "cold_dev.csv").read_text().splitlines()[1:]
               if ln.split(",")[5:7] == ["zen2", "1"] and ln.split(",")[21] == "1"]
    variants = {c[1] for c in plotted}
    expected = {
        "v62-live", "v42-final", "r0-int8-r6", "parakeet-tdt-v3-int8", "parakeet-v3-onnxasr-int8",
        "nemotron-en-560", "nemotron-en-160", "nemotron-35", "moonshine-small", "moonshine-tiny",
        "vosk-small", "vosk-large", "whispercpp-stream-tiny", "whispercpp-stream-base",
    }
    assert variants == expected, f"unexpected plotted set: {sorted(variants)}"
    # Dynamic complete-panel WER ranking includes both Isosyll modes + all 15 public comparators (17 total)
    rec = _records()
    assert rec["ColdCompletePanelCount"]["raw"] == 17
    assert rec["ColdHeadWerRank"]["raw"] == RANK42, f"expected v4.2.0 final rank {RANK42}, got {rec['ColdHeadWerRank']['raw']}"
    readme_txt = (pd.REPO / "README.md").read_text(encoding="utf-8")
    for must in ("| **Isosyll v6.2.0 live (160 ms, +LM)** |", "| **Isosyll v6.2.0 final** |",
                 "| Zipformer INT8 (320 ms) |", "| Moonshine Tiny Streaming |", "| Vosk Small |",
                 "| Nemotron 0.6B (560 ms) § |", "| Parakeet TDT v3 (onnx-asr) |", "| Whisper.cpp Tiny § |",
                 "27.3×", "0.378", "4.58", "`--no-live-rerank` restores v6.1.0 live",
                 "<!-- install:start -->", "<!-- install:end -->",
                 "released by owner decision after missing registered edit gates",
                 "docs/ultra/releases/v4.2.0.md", "[docs/release.md](docs/release.md)",
                 "curl -fsSL https://github.com/neverhuman/jsr/releases/latest/download/install.sh | sh",
                 "isosyll transcribe", "ssh-keygen -Y verify"):
        assert must in readme_txt, f"README missing required comparator/install item: {must!r}"
    assert "−0.94 pp" not in readme_txt and "−3.36 pp" not in readme_txt
    for banned in ("Isosyll live greedy", "Isosyll live +LM (320 ms)", "| **Isosyll final (commit)** |", "33.3×", "RC2", "v3.1.0", "v3.0.0"):
        assert banned not in readme_txt.split("<!-- install:start -->")[0], f"README hero shows a prior/variant mode: {banned!r}"
    # Hero plot: two Isosyll marks (v4.2.0 final, live) vs all 12 timed comparators; y is dev-clean WER, x is energy; only ours are diamonds.
    hero_tex = (PAPER / "figures" / "money_focused.tex").read_text(encoding="utf-8")
    layout = (DATA / "money_layout.tex").read_text(encoding="utf-8")
    for must_tex in ("Isosyll live", r"\HeroFinalLabel", r"\FinFullClean", "Zipformer INT8", "Moonshine Tiny", "Moonshine Small",
                     "Nemotron 560", "Nemotron 160", "Nemotron 3.5", "Parakeet onnx-asr", "Parakeet sherpa-onnx",
                     r"\HeroRatio$\times$", "Zipformer INT8's throughput", r"\VsEnergyPctOne", "of its energy per audio-second",
                     r"\HeroBarTitle", r"\HeroOffScale", r"\HeroRampHex", r"\HeroRampTicks",
                     r"\ourdiamond", "large diamonds: Isosyll only",
                     "Isosyll vs.\\ all", "names colored by throughput"):
        assert must_tex in hero_tex, f"money_focused.tex missing {must_tex!r}"
    assert r"\def\HeroFinalLabel{Isosyll v" in layout, "money_layout.tex missing HeroFinalLabel"
    assert "Vosk Small" in layout and "Whisper" in layout, "off-scale systems must still appear in the generated OffScale note"
    for banned in ("Isosyll live greedy", "HeroLiveGreedy", "HeroLiveLmWide", "HeroRatioWide", "HeroRatioMoon",
                   "HeroEnergyRatioNemo", "BarPt", "HeroHaveEnergy", "Idle-subtracted core energy (J/audio-s", "H0 lighter",
                   "HeroZipSpeed", "HeroZipWer", "HeroLiveLmSpeed", "HeroLiveLmWer", "HeroFinalSpeed", "HeroFinalWer",
                   "320", "v3.0.0", "HeroOldLive", "HeroOldFinal", "v3.2.0", "figblue!35,densely dashed"):
        assert banned not in hero_tex, banned
    assert r"\ourdiamond{LiveLm}" in hero_tex and r"\ourdiamond{Final}" in hero_tex
    assert r"begin{scope}[shift={(axis cs:" not in hero_tex
    assert r"($(axis cs:" not in hero_tex
    caption = rec["MoneyMarksCaption"]["value"]
    # energy honesty: every floor-included system is named on the hero itself, in the caption, and the
    # colorbar only says "idle-subtracted" when no colored value includes the idle floor
    layout = (DATA / "money_layout.tex").read_text(encoding="utf-8")
    assert r"\HeroEnergyNote" in hero_tex
    if "include it" in caption or "floor included" in layout:
        for name in ("Moonshine Tiny", "Nemotron 560"):
            assert name in caption and name in layout, name
        assert r"\def\HeroBarTitle{Energy per audio-second (J, log)}" in layout
        assert "Isosyll live and Zipformer INT8 in the same blocks" in caption
    # the energy clause names the R7 campaign only when every coloured value comes from it, and then says
    # where the energy comes from (73-clip subset) and how the R6 callout relates to the R7 colours
    assert ("all from the R7 matched campaign" in caption) != ("others in separate sessions" in caption), caption
    if "all from the R7 matched campaign" in caption:
        r7_pct = rec["RsevenEnergyPct"]["value"]
        assert r"\RsevenClips-clip subset" in caption and r"\RsevenCleanMin--\RsevenCleanMax" in caption
        assert rf"the \VsEnergyPctOne\% callout is the paired R6 full-panel run; the R7 colours give {r7_pct}\%" in caption
        # one energy method per column: Table I, the README table and the brief heat maps are all R7
        table = (DATA / "table_measured.tex").read_text(encoding="utf-8")
        body = [ln for ln in table.splitlines() if ln.count("&") == 8]
        assert body and all("EnergyRseven}" in ln.rsplit("&", 1)[1] for ln in body), "Table I energy column is not all R7"
        assert "Watts" not in table
        block = readme_txt.split("<!-- money-plot:start -->")[1].split("<!-- money-plot:end -->")[0]
        assert "| — |" not in block and "include the core idle floor" not in block
        assert "R7 matched campaign: idle-subtracted core J per audio-second" in block
        for brief in ("ceo-brief.tex", "cto-brief.tex"):
            btxt = (pd.REPO / "docs" / "briefs" / "src" / brief).read_text(encoding="utf-8")
            assert "not shown here" not in btxt and "omitted here" not in btxt and r"\hmna" not in btxt, brief
            assert "R7 matched campaign: idle-subtracted core J per audio-second" in btxt, brief
    assert "not wall power" in caption and caption.count("not wall power") == 1 and caption.count(". ") == 1, caption
    # Claims remain asserted in the paper sources and records
    sections = {p.name: p.read_text(encoding="utf-8") for p in (PAPER / "sections").glob("*.tex")}
    assert "Head-to-head with Zipformer INT8" in (DATA / "table_versus.tex").read_text()
    assert rec["VsVerdictTwo"]["value"] == "lower than" and "VsVerdictTwo" in sections["results.tex"]
    assert rec["ColdComparatorCount"]["raw"] == 12 and "ColdComparatorCount" in sections["related.tex"]
    # Zero non-plotted legacy rows in cold_dev.csv
    all_csv = [ln.split(",")[1] for ln in (DATA / "cold_dev.csv").read_text().splitlines()[1:]]
    v31_unplotted = {"rc2-live-lm", "rc2-final", "rc2-live-greedy", "rc2-live-lm320", "rc1-ema-live", "rc1-ema-final", "r0-int8", "v41-final", "v41-live-lm"}  # earlier releases, unplotted (v41-live-lm = v6.2 --no-live-rerank)
    assert set(all_csv) == variants | v31_unplotted, f"cold_dev.csv holds unexpected rows: {set(all_csv) - variants - v31_unplotted}"
    # Release provenance must never borrow older checkpoint receipts
    rel_ev = (DATA / "evidence" / "xbabe0-v3-release.jsonl").read_text(encoding="utf-8")
    for old_ck in ("a1-30000", "a1-20000", "h22ctl", "d2e", "4701787c"):
        assert old_ck not in rel_ev.lower(), f"release evidence references older checkpoint {old_ck!r}"
    # Zero banned legacy tokens across every rendered and source file
    targets = [
        pd.REPO / "README.md",
        PAPER / "paper.tex",
        DATA / "systems.json",
        DATA / "cold_dev.csv",
        DATA / "money_layout.tex",
        DATA / "money_readme.md",
        DATA / "table_measured.tex",
        DATA / "metrics.tex",
        DATA / "SOURCES.md",
        *sorted((PAPER / "sections").glob("*.tex")),
        *sorted((PAPER / "figures").glob("*.tex")),
        *sorted((DATA / "evidence").glob("*.jsonl")),
    ]
    hits = {}
    for p in targets:
        found = sorted(set(BANNED_LEGACY_RE.findall(p.read_text(encoding="utf-8"))))
        if found:
            hits[str(p.relative_to(pd.REPO))] = found
    if shutil.which("pdftotext") and (PAPER / "paper.pdf").is_file():
        pdf_txt = subprocess.check_output(["pdftotext", str(PAPER / "paper.pdf"), "-"], text=True)
        pdf_hits = sorted(set(BANNED_LEGACY_RE.findall(pdf_txt)))
        if pdf_hits:
            hits["docs/paper/paper.pdf"] = pdf_hits
    assert not hits, f"legacy models/reports/tokens leaked into clean-release presentation: {hits}"


def test_fallbacks_cover_every_macro_the_sections_use():
    sec = PAPER / "sections"
    used = set()
    for p in sorted(sec.glob("*.tex")):
        if p.name != "fallbacks.tex":
            used |= set(re.findall(r"\\([A-Z][A-Za-z]+)", re.sub(r"(?<!\\)%.*", "", p.read_text())))
    own = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER / "paper.tex").read_text()))
    own |= {"Cref", "IEEEkeywords", "IfFileExists", "Delta", "Sigma", "Omega", "Big", "Bigl", "Bigr", "LaTeX", "TeX"}
    listed = set(re.findall(r"\\providecommand\{\\([A-Za-z]+)\}", (sec / "fallbacks.tex").read_text()))
    assert used - own <= listed, f"add to sections/fallbacks.tex: {sorted(used - own - listed)}"
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (DATA / "metrics.tex").read_text()))
    assert used - own <= defined, f"used in sections but not generated (prints ??): {sorted(used - own - defined)}"


def test_readme_shows_the_current_figure_block():
    """README.md carries the generated Figure 1 block verbatim, so its numbers cannot go stale silently."""
    block = (DATA / "money_readme.md").read_text().rstrip("\n")
    readme = (pd.REPO / "README.md").read_text()
    assert readme.count(publish.START) == 1 and readme.count(publish.END) == 1
    shown = readme[readme.index(publish.START):readme.index(publish.END) + len(publish.END)]
    assert shown == block, f"README.md shows an old Figure 1 block; {REFRESH}"
    title, tagline, summary, image, caption, *_ = [
        line for line in readme.splitlines()
        if line and not line.startswith(("<!--", "[![", "| "))  # brief badges and audience table sit above Figure 1
    ]
    paper_title = re.search(r"\\newcommand\{\\PaperTitle\}\{([^}]+)\}", (DATA / "metrics.tex").read_text())
    assert paper_title and title == f"# {paper_title[1]}"
    descriptor = re.search(r"\\newcommand\{\\PaperDescriptor\}\{([^}]+)\}", (DATA / "metrics.tex").read_text())
    assert descriptor and tagline == f"**{descriptor[1]}**"
    assert summary == SUMMARY42, summary
    assert image.startswith(f"![{paper_title[1]}. ") and image.endswith("(docs/paper/money.png)")
    assert caption.startswith("**Figure 1.**") and "[Paper](docs/paper/paper.pdf)" in caption
    assert "unselected DEV" in caption and "docs/ultra/releases/v4.2.0.md" in caption
    table = re.findall(r"^\| .*", block, flags=re.M)
    pairs = json.loads((DATA / "systems.json").read_text())["versus"]["pairs"]
    assert len(table) == 1 + 2 + 12, "all-comparator table: header + Isosyll final and v6.2.0 live + 12 timed public comparators"
    assert "| **Isosyll v6.2.0 live (160 ms, +LM)** |" in block
    assert len(pairs) == 2
    labels = [m.group(1) for m in re.finditer(r"^- \*\*(.+?)\.\*\*", block, flags=re.M)]
    assert labels == ["Built for always-on, on-device live transcription",
                      "Lowest clean WER among timed CPU recognizers at ≥14× real time", "Two small artifacts",
                      "Bit-exact pure-Rust engine"]
    assert all(len(b.splitlines()) == 1 for b in re.findall(r"^- \*\*.*$", block, flags=re.M)), "one source line per bullet"


def test_release_branding_is_consistent():
    """Binding brand spec (owner, 2026-11-24): the system is Isosyll; exact title, descriptor;
    the historical name ULTRA and the old v3.0.1 release appear nowhere in the README."""
    expected_title = "Isosyll: Always Listening, Barely Computing"
    expected_descriptor = "Bit-Exact Streaming Speech Recognition on One CPU Core"
    expected_authors = ("Jepson Taylor, Ricky Ray Butler, Jordan Morrow, Alton Alexander, "
                        "Jordan Hildebrandt, and Besterlyne Jirongo")
    metrics_txt = (DATA / "metrics.tex").read_text(encoding="utf-8")
    assert f"\\newcommand{{\\PaperTitle}}{{{expected_title}}}" in metrics_txt
    assert f"\\newcommand{{\\PaperDescriptor}}{{{expected_descriptor}}}" in metrics_txt
    paper_tex = (PAPER / "paper.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\ultra}{Isosyll\xspace}" in paper_tex
    assert r"pdftitle={\PaperTitle}" in paper_tex and f"pdfauthor={{{expected_authors}}}" in paper_tex
    assert "Always listening, barely computing." in (PAPER / "sections" / "intro.tex").read_text(encoding="utf-8")

    readme = (pd.REPO / "README.md").read_text(encoding="utf-8")
    assert readme.startswith(f"# {expected_title}\n")
    assert "| **Isosyll v6.2.0 live (160 ms, +LM)** |" in readme
    assert "v3.0.1" not in readme, "v3.0.1 leaked into README"
    assert not re.search(r"\bULTRA\b", readme), "display name ULTRA in README"
    for path in (DATA / "metrics.tex", DATA / "money_layout.tex", DATA / "money_readme.md"):
        assert not re.search(r"\bULTRA\b", path.read_text(encoding="utf-8")), f"display name ULTRA in {path.name}"

    brand_re = re.compile(r"\b(?:ULTRA-S|Ultra-S|Isosyll-S|Ossicle|ISOSYLL|IsoSyll)\b|ULTRA v3\.0 \(|(?<!M3 )(?<!Apple M3 )\bUltra\b")
    targets: dict[str, str] = {"README.md": readme}
    for path in (
        PAPER / "paper.tex", DATA / "systems.json", DATA / "metrics.tex", DATA / "money_layout.tex",
        *sorted((PAPER / "sections").glob("*.tex")), *sorted((PAPER / "figures").glob("*.tex")),
        *sorted((DATA / "evidence").glob("*.jsonl")),
    ):
        txt = path.read_text(encoding="utf-8")
        targets[str(path.relative_to(pd.REPO))] = txt
        assert "v3.0.1" not in txt, f"v3.0.1 leaked into {path.relative_to(pd.REPO)}"
    if shutil.which("pdftotext") and (PAPER / "paper.pdf").is_file():
        pdf_txt = subprocess.check_output(["pdftotext", str(PAPER / "paper.pdf"), "-"], text=True)
        targets["docs/paper/paper.pdf"] = pdf_txt
        assert "v3.0.1" not in pdf_txt, "v3.0.1 leaked into docs/paper/paper.pdf"
    hits = {}
    for name, txt in targets.items():
        found = sorted(set(brand_re.findall(txt)))
        if found:
            hits[name] = found
    assert not hits, f"brand-spec violations found: {hits}"
    if shutil.which("pdfinfo") and (PAPER / "paper.pdf").is_file():
        info = subprocess.check_output(["pdfinfo", str(PAPER / "paper.pdf")], text=True)
        title_m = re.search(r"^Title:[ \t]*(.*)$", info, flags=re.M)
        author_m = re.search(r"^Author:[ \t]*(.*)$", info, flags=re.M)
        assert title_m and title_m.group(1).strip() == expected_title, f"unexpected pdfinfo Title: {title_m and title_m.group(1)!r}"
        assert author_m and author_m.group(1).strip() == expected_authors, f"unexpected pdfinfo Author: {author_m and author_m.group(1)!r}"


def test_money_png_was_exported_from_the_current_inputs():
    """docs/paper/money.png is stamped with the hash of the files Figure 1 is drawn from."""
    png = PAPER / "money.png"
    assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"docs/paper/money.png is missing; {REFRESH}"
    stamp = (pd.REPO / publish.STAMP).read_text().strip()
    assert stamp == publish.figure_digest(pd.REPO), f"docs/paper/money.png is older than its data; {REFRESH}"


def test_reported_numbers_never_reach_a_measured_file():
    for name in ("cold_dev.csv", "money_layout.tex", "money_frontier.csv", "table_measured.tex"):
        text = (DATA / name).read_text()
        assert "Rep" not in text and "reported" not in text, name
    figures = "".join(p.read_text() for p in sorted((PAPER / "figures").glob("*.tex")))
    assert "\\Rep" not in figures, "a published number is drawn in a figure"


def test_reported_values_are_printed_in_their_quoted_source_line(tmp_path):
    import pytest

    doc = json.loads((DATA / "reported.json").read_text())
    for rid, v in doc["values"].items():
        assert v["source"] in doc["sources"], rid
        assert re.search(r"(?<![\d.])" + re.escape(v["text"]) + r"(?!\d)", v["quote"].replace(",", "")), rid
    root = tmp_path / "repo"
    shutil.copytree(DATA, root / pd.DATA)
    doc["values"]["RepPvCheetahWerAvg"]["text"] = "6.6"  # not what the quoted line says
    (root / pd.DATA / "reported.json").write_text(json.dumps(doc))
    with pytest.raises(pd.PaperDataError, match="does not appear in its quoted source line"):
        reported.add_reported(root, records.Records())


def test_every_citation_key_exists():
    keys = set(re.findall(r"^@\w+\{([^,]+),", (PAPER / "refs.bib").read_text(), flags=re.M))
    used = set()
    for p in sorted((PAPER / "sections").glob("*.tex")):
        for group in re.findall(r"\\cite\{([^}]*)\}", p.read_text()):
            used |= {k.strip() for k in group.split(",")}
    systems = json.loads((DATA / "systems.json").read_text())
    used |= {k for v in systems["variants"].values() for k in v.get("cite", [])}
    assert used <= keys, f"cited but not in refs.bib: {sorted(used - keys)}"


def test_measured_table_has_one_line_per_measured_system_and_only_generated_cells():
    table = (DATA / "table_measured.tex").read_text()
    macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (DATA / "metrics.tex").read_text()))
    cells = set(re.findall(r"\\(Cold[A-Za-z]+)", table))
    assert cells and cells <= macros, f"table cells without a macro: {sorted(cells - macros)}"
    plain = [ln.split(",") for ln in (DATA / "cold_dev.csv").read_text().splitlines()[1:]]
    drawn = [c for c in plain if c[21] == "1"]
    from tools.paper_data.heat import SHOW_FINAL
    shown = [c for c in drawn if SHOW_FINAL or c[1] != "v42-final"]
    assert len(re.findall(r"\\Cold[A-Za-z]+Speed[A-Za-z]*\} &", table)) == len(shown), "one row per plotted system: Isosyll live and 12 comparators"
    assert "Isosyll live" in table and "v3." not in table and "\\hmcell{" in table


def test_readme_and_paper_omit_v4_dead_end_fluff():
    readme = (pd.REPO / "README.md").read_text()
    assert publish.V4_START not in readme and "What we tried in V4" not in readme
    paper_tex = (PAPER / "paper.tex").read_text()
    assert "sections/v4_findings.tex" not in paper_tex
    results = (PAPER / "sections" / "results.tex").read_text()
    assert "sections/fig_comparison.tex" not in results
    assert "AudioZOneThirtyDelta" in (PAPER / "sections" / "engine.tex").read_text()


def test_release_is_stated_as_owner_decision_not_a_gate_pass():
    """v4.2.0: the final pass meets its gates; live (unchanged since v4.1.0) shipped by owner decision after missing its own."""
    readme = (pd.REPO / "README.md").read_text()
    assert "released by owner decision after missing registered edit gates" in readme
    assert "meets its registered edit gates" in readme
    for name in ("abstract", "limitations"):
        txt = (PAPER / "sections" / f"{name}.tex").read_text()
        assert "owner decision" in txt and "LookLivePanelEdits" in txt and "CandGateLivePanel" in txt, name
    lim = (PAPER / "sections" / "limitations.tex").read_text()
    assert "FinPanelEdits" in lim and "CandGateFinalPanel" in lim and "FinFullEdits" in lim and "CandGateFinalFull" in lim
    assert "FinGateBudgetPct" in lim and "owner choice" in lim
    rec = _records()
    assert rec["LookLivePanelEdits"]["raw"] > rec["CandGateLivePanel"]["raw"], "the live panel gate is no longer missed; reword"
    assert rec["FinPanelEdits"]["raw"] <= rec["CandGateFinalPanel"]["raw"], "the final panel gate is no longer met; reword"
    assert rec["FinFullEdits"]["raw"] <= rec["CandGateFinalFull"]["raw"], "the full-DEV final gate is no longer met; reword"


def test_ratios_to_zipformer_are_medians_of_within_block_ratios():
    """Paired ratios come from the same-block Zipformer anchor of the R14 (v6.2.0 live) and R9 (v4.2.0 final) blocks: medians of within-block ratios."""
    import statistics
    rec = _records()
    t14, t9 = DATA / "raw/release_v62/r14", DATA / "raw/release_v42/timing_interleaved"
    r14 = lambda b, arm: json.loads((t14 / f"b{b}-r14-{arm}.json").read_text())
    r9 = lambda b, arm: json.loads((t9 / b / f"{arm}.json").read_text())
    for key, load, blocks, arm in (("VsSpeedXOne", r14, range(1, 9), "rc-live-730"),
                                   ("VsSpeedXTwo", r9, ("block1", "block2", "block3"), "v42-final-730")):
        clean = lambda b, a: load(b, a)["clean_repetitions"]["core"] == 1
        both = [b for b in blocks if clean(b, arm) and clean(b, "anchor730-zip")]  # core-clean blocks of both arms
        assert len(both) >= 2, (arm, both)
        ratio = statistics.median(load(b, "anchor730-zip")["cpu_s_per_audio_s"] / load(b, arm)["cpu_s_per_audio_s"] for b in both)
        energy = statistics.median(load(b, arm)["joules_per_audio_s"] / load(b, "anchor730-zip")["joules_per_audio_s"] for b in both)
        assert abs(rec[key]["raw"] - ratio) < 5e-5, key
        if key == "VsSpeedXOne":
            assert rec["VsEnergyPctOne"]["value"] == f"{100 * energy:.0f}", (rec["VsEnergyPctOne"]["value"], energy)
    assert rec["VsSpeedXTwo"]["value"] == SPEEDX42 and rec["VsEnergyPctTwo"]["value"] == ENERGYPCT42
    block = (DATA / "money_readme.md").read_text()
    assert "**2.0×**" in block and "**64%**" in block  # README rounds the paired speed (2.04) to one decimal
    assert rec["VsSpeedXOne"]["value"] == "2.04" and rec["VsEnergyPctOne"]["value"] == "64"


def test_paper_holds_only_isosyll_live_and_final():
    """No prior version, greedy, 320 ms or wide variant, delta-vs-prior column or registered-look table survives in the paper."""
    banned = re.compile(r"v3\.0\.0|\\PriorVer|\\ReleaseVer|VsPrior|VsGreedy|VsWide|LiveGreedy|LmWide|LmEight|\b320\\?,?\s*ms (?:chunk|live)|\bgreedy\b|prior release|prior artifact|RC1|RC2|[Ww]ide variant", re.I)
    files = [PAPER / "paper.tex", DATA / "table_measured.tex", DATA / "table_versus.tex", DATA / "metrics.tex",
             *sorted((PAPER / "sections").glob("*.tex"))]
    hits = {}
    for p in files:
        txt = re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))
        if p.name == "metrics.tex":
            txt = "\n".join(ln for ln in txt.splitlines() if not ln.startswith("\\newcommand{\\Hero"))
        found = sorted(set(m.group(0) for m in banned.finditer(txt)))
        if found:
            hits[p.name] = found
    assert not hits, f"prior or variant content in the paper: {hits}"
    assert not (PAPER / "sections" / "v4_findings.tex").exists() and not (PAPER / "sections" / "fig_comparison.tex").exists()
    for gone in ("tab:candidate", "tab:repro", "tab:hardware", "tab:metrics", "tab:capacity", "sec:candidate", "sec:capacity"):
        assert gone not in "".join(p.read_text() for p in (PAPER / "sections").glob("*.tex")), gone


def test_paper_is_at_most_nine_pages_and_names_no_github_account():
    paper_tex = (PAPER / "paper.tex").read_text()
    sources = paper_tex + "".join(p.read_text() for p in sorted((PAPER / "sections").glob("*.tex"))) \
        + "".join(p.read_text() for p in sorted(DATA.glob("*.tex")))
    forbidden = ("neverhuman/jsr", "github.com/neverhuman", "neverhumanbot")
    for bad in forbidden:
        assert bad not in sources, bad
    if shutil.which("pdfinfo") and (PAPER / "paper.pdf").is_file():
        pages = int(re.search(r"^Pages:\s+(\d+)", subprocess.check_output(["pdfinfo", str(PAPER / "paper.pdf")], text=True), re.M)[1])
        assert pages <= 9, f"paper is {pages} pages; the limit is 9 (target 8)"
        text = subprocess.check_output(["pdftotext", str(PAPER / "paper.pdf"), "-"], text=True)
        for bad in forbidden:
            assert bad not in text, f"{bad} in paper.pdf"


def test_four_backend_claim_is_scoped_to_main_not_the_release_binary():
    rec = _records()
    assert rec["ScalarDiffs"]["raw"] == 0 and rec["ScalarUtts"]["raw"] == 730
    engine = (PAPER / "sections" / "engine.tex").read_text()
    assert "development build a forced scalar backend" in engine and "ScalarDiffs" in engine and "ScalarUtts" in engine


def test_headline_precision_gate_scope_and_install_sample_are_exact():
    readme = (pd.REPO / "README.md").read_text()
    block = (DATA / "money_readme.md").read_text()
    for must in ("27.3×", "0.378 J/audio-s", "4.79%", "4.24%", "4.32%", "2.34%", "2.63%", "3.03%", "2.82%",
                 "≥14×", "paired R9 full-panel",
                 "−0.46 [−0.67, −0.28] pp", "−0.75 pp",
                 "| J/audio-s |", "Dev-clean WER", "idle-subtracted", "paired R14 full-panel", "160 ms chunks",
                 "lowest clean WER among timed CPU recognizers at ≥14×"):
        assert must in block, must
    assert "lowest clean WER of any timed CPU recognizer" not in block
    assert "0.003" not in block and "half latency" not in block
    # install block: one-line installer, signed manual path with the release key, and the run commands
    install = re.search(r"(?ms)^<!-- install:start -->\n## Install\n.*?^<!-- install:end -->", readme)
    assert install, "README install block must start with `## Install`"
    install = install[0]
    assert "\ncurl -fsSL https://github.com/neverhuman/jsr/releases/latest/download/install.sh | sh\n" in install
    assert "isosyll transcribe meeting.wav" in install and "isosyll transcribe --mode live" in install
    assert "SHA256:Z6YS73tC3B1XPvdmAWA9z+IM2vc2Tmch7AZmiyX0nqA" in install
    assert "docs/install.md#verify-and-unpack-by-hand" in install and "<wav-dir>" not in install
    guide = (pd.REPO / "docs/install.md").read_text()
    manual = guide.split("## Verify and unpack by hand\n", 1)[1]
    assert 'signers="$PWD/docs/ultra/releases/allowed_signers"' in manual
    assert 'ssh-keygen -Y verify -f "$signers"' in manual and "-s SHA256SUMS.sig < SHA256SUMS" in manual
    assert "set -euo pipefail" in manual
    assert manual.index("ssh-keygen -Y verify") < manual.index('for f in "$bundle" "$model"')
    assert manual.index("sha256sum -c selected.sha256") < manual.index('tar -xzf "$bundle"')
    assert "[docs/release.md](docs/release.md)" in install
    release = (pd.REPO / "docs/release.md").read_text()
    assert "<wav-dir>" not in release and "{\"id\", \"hyp\"}" in release
    rc2 = (pd.REPO / "docs/ultra/releases/v3.1.0-rc2.md").read_text()
    assert "Historical record" in rc2 and "v3.1.0.md" in rc2 and "are complete" in rc2 and "Pending: the quiet-host" not in rc2
    # intro/limitations claims are scoped to the matched Zipformer, and benchmark energy is in J per audio-second
    rec = _records()
    for rid in ("ColdIntroLiveItem", "ColdSpeedSentence", "ColdMemorySentence", "ColdIntroContrib", "ColdLimitLive", "ColdConclusionResult", "ColdWattsSentence"):
        text = rec[rid]["value"]
        assert "every comparator" not in text and not re.search(r"\d\\,W\b", text), rid
    assert "J per audio-second" in rec["ColdIntroLiveItem"]["value"] and "matched streaming" in rec["ColdIntroLiveItem"]["value"]


def test_final_has_lowest_clean_wer_at_14x():
    """The claim 'lowest clean WER among timed CPU recognizers at >=14x' holds on the plotted 400-utt clean split."""
    import csv
    with (DATA / "cold_dev.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["plot"] == "1"]
    fast = [r for r in rows if float(r["speed"]) >= 14.0]
    assert {r["variant"] for r in fast} == {"v42-final", "v62-live", "r0-int8-r6"}
    best = min(fast, key=lambda r: float(r["wer_clean"]))
    assert best["variant"] == "v42-final"
    assert all(r["variant"] == "v42-final" or float(r["wer_clean"]) > float(best["wer_clean"]) for r in fast)
