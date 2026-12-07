"""Build crisp 6-slide 3-minute (180s) CS1952A presentation deck with timed speaker notes."""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


_THIS_DIR = Path(__file__).resolve().parent
_FIG_DIR = _THIS_DIR / "artifacts" / "oscar_results" / "figures"
_OUT_PPTX = _THIS_DIR / "CS1952A_Visual_Preference_Transfer_3min.pptx"

C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_NAVY_MID = RGBColor(0x1E, 0x29, 0x3B)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_LIGHT = RGBColor(0xF0, 0xFD, 0xFA)
C_TEAL_BRIGHT = RGBColor(0x5E, 0xEA, 0xD4)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_SLATE = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_HEAD = "Calibri"
FONT_BODY = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_col, line_col=None, line_pt=1.0, rounded=False):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_col
    if line_col is not None:
        sh.line.color.rgb = line_col
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    if rounded and hasattr(sh, "adjustments") and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.06
    return sh


def add_text(slide, x, y, w, h, text, size=16, bold=False, color=C_NAVY, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_BODY
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=16, space_after=14, bullet_col=C_TEAL):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.20
        lead, rest = item
        for txt, bld, col in (("▪ ", True, bullet_col), (lead, True, C_NAVY), (rest, False, C_SLATE)):
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_BODY
            r.font.size = Pt(size)
            r.font.bold = bld
            r.font.color.rgb = col
    return tb


def add_header(slide, kicker, title, slide_num, time_tag):
    set_bg(slide, C_BG)
    add_rect(slide, 0, 0, 13.333, 0.08, C_TEAL)
    add_text(slide, 0.55, 0.20, 9.5, 0.28, kicker.upper(), size=11, bold=True, color=C_TEAL)
    add_text(slide, 10.6, 0.20, 2.18, 0.28, time_tag, size=10.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.55, 0.48, 12.2, 0.56, title, size=26, bold=True, color=C_NAVY)
    add_rect(slide, 0.55, 1.09, 12.23, 0.02, C_BORDER)
    add_text(slide, 0.55, 7.12, 10.0, 0.28, "CS1952A  |  Visual Preference Transfer for Unsupervised Skill Discovery", size=9.5, color=C_MUTED)
    add_text(slide, 11.6, 7.12, 1.18, 0.28, f"{slide_num} / 6", size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h):
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    box_aspect = max_w / float(max_h)
    if aspect >= box_aspect:
        w = max_w
        h = w / aspect
        dx, dy = 0.0, (max_h - h) / 2.0
    else:
        h = max_h
        w = h * aspect
        dx, dy = (max_w - w) / 2.0, 0.0
    slide.shapes.add_picture(str(img_path), Inches(x + dx), Inches(y + dy), width=Inches(w), height=Inches(h))


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_3min_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    notes_list = []

    # =========================================================================
    # SLIDE 1: TITLE & HOOK (0:00–0:20, ~40 words)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 0.24, 7.5, C_TEAL)
    add_rect(s1, 0.24, 0, 13.093, 0.08, C_TEAL_BRIGHT)

    add_text(s1, 0.85, 0.90, 11.5, 0.38, "CS1952A FINAL PROJECT  |  3-MINUTE OVERVIEW", size=12.5, bold=True, color=C_TEAL_BRIGHT)
    add_text(
        s1, 0.85, 1.55, 11.6, 1.90,
        "Visual Preference Transfer for\nUnsupervised Skill Discovery",
        size=46, bold=True, color=C_WHITE,
    )
    add_text(
        s1, 0.85, 3.65, 11.4, 0.85,
        "Steering State-Normalized METRA with 8 Source Videos, Frozen DINOv2 & Auto-Scaled Rewards",
        size=20.5, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    add_rect(s1, 0.85, 4.95, 11.65, 1.15, C_NAVY_MID, C_TEAL_BRIGHT, line_pt=1.5, rounded=True)
    add_text(
        s1, 1.12, 5.18, 11.1, 0.72,
        "Preference scorer fitted on 8 clips of one quadruped  →  90.2% final-half uprightness and +142% primary locomotion vs. vanilla METRA on a target quadruped absent from the source clips (zero target preference labels).",
        size=15.5, bold=True, color=C_WHITE,
    )

    n1 = (
        "[0:00-0:20 | ~40 words]\n"
        "Unsupervised skill discovery can learn diverse locomotion skills without hand-crafted rewards, "
        "but it often finds fast ways to flip upside-down. Today I'll show how a visual preference scorer "
        "fitted on just eight clips of one quadruped trains upright locomotion on a new quadruped—with zero target preference labels."
    )
    add_notes(s1, n1)
    notes_list.append(("Slide 1", n1))

    # =========================================================================
    # SLIDE 2: MOTIVATION (0:20–0:50, ~65 words)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Motivation", "Unguided METRA Learns to Tumble; Prior Visual Rewards Break", 2, "0:20 – 0:50")

    # Left visual hook: Vanilla METRA tumbling red quadruped
    add_rect(s2, 0.55, 1.32, 6.10, 5.45, C_WHITE, C_RED, line_pt=1.4, rounded=True)
    add_text(s2, 0.75, 1.46, 5.70, 0.40, "Observed Vanilla METRA Failure (Unseen Red Quadruped)", size=14.5, bold=True, color=C_RED)
    add_picture_fit(s2, _FIG_DIR / "slide3m_fig_tumble_hook.png", 0.70, 1.95, 5.80, 3.60)
    add_rect(s2, 0.75, 5.75, 5.70, 0.82, RGBColor(0xFE, 0xF2, 0xF2), C_RED, line_pt=1.0, rounded=True)
    add_text(
        s2, 0.92, 5.86, 5.36, 0.62,
        "Only 13.1% final-half upright across 3 seeds — agents flip onto their backs and slide to reach distant states.",
        size=13.0, bold=True, color=C_RED,
    )

    # Right: 3 concise bullets
    add_rect(s2, 6.95, 1.32, 5.83, 5.45, C_WHITE, C_BORDER, line_pt=1.0, rounded=True)
    add_text(s2, 7.20, 1.50, 5.35, 0.40, "Why Prior Fixes Fall Short in Our Runs", size=16, bold=True, color=C_NAVY)
    add_bullets(
        s2, 7.20, 2.08, 5.35, 4.45,
        [
            ("Unguided METRA: ", "Encourages skills that reach temporally distant states, with no preference for upright posture."),
            ("RGB Classifiers (DoDont): ", "Overfit source appearance/color and reverse preference ordering on negative intrinsic rewards under multiplicative weighting."),
            ("Generic Motion (FrameDiff) & Fixed λ: ", "Motion-only rewards fast inverted flailing, while fixed raw λ breaks across scorers and robots."),
        ],
        size=15.5, space_after=22, bullet_col=C_RED,
    )

    n2 = (
        "[0:20-0:50 | ~65 words]\n"
        "METRA encourages skills that reach temporally distant states, which gives great exploration—but no notion of good posture. "
        "On this target quadruped, vanilla METRA stays upright only 13% of the final half because flipping and sliding still covers ground. "
        "In our runs, raw RGB classifiers overfit source color, motion-only rewards still allow inverted flailing, "
        "and manually tuned scalar weights break whenever we switch scorers or robots."
    )
    add_notes(s2, n2)
    notes_list.append(("Slide 2", n2))

    # =========================================================================
    # SLIDE 3: METHOD (0:50–1:30, ~95 words)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Method", "Posture-Gated Frozen DINOv2 + Auto-Scaled Additive Bonus", 3, "0:50 – 1:30")

    add_rect(s3, 0.55, 1.30, 12.23, 4.35, C_WHITE, C_BORDER, line_pt=1.0, rounded=True)
    add_picture_fit(s3, _FIG_DIR / "slide3m_fig_method.png", 0.65, 1.38, 12.03, 4.18)

    # Bottom 2 crisp highlight pills
    add_rect(s3, 0.55, 5.84, 5.95, 1.08, C_TEAL_LIGHT, C_TEAL, line_pt=1.2, rounded=True)
    add_text(s3, 0.76, 5.94, 5.55, 0.30, "Why Posture-Gated DINOv2?", size=13.5, bold=True, color=C_TEAL)
    add_text(s3, 0.76, 6.26, 5.55, 0.58, "Separates 3D pose (CLS prototype) from locomotion (patch deltas), throttling positive motion only when inverted.", size=12.0, color=C_NAVY)

    add_rect(s3, 6.80, 5.84, 5.98, 1.08, RGBColor(0xFE, 0xF3, 0xC7), C_AMBER, line_pt=1.2, rounded=True)
    add_text(s3, 7.01, 5.94, 5.58, 0.30, "Why Dimensionless Ratio Scaling (ρ = 0.25)?", size=13.5, bold=True, color=C_AMBER)
    add_text(s3, 7.01, 6.26, 5.58, 0.58, "Reuses one target scale ratio across runs (std(bonus) ≈ 25% of std(r_M)) without manual per-robot tuning.", size=12.0, color=C_NAVY)

    n3 = (
        "[0:50-1:30 | ~88 words]\n"
        "Our method has four steps. First, we fit a frozen visual scorer on eight clips of one source quadruped—four walking, four random—with zero target labels or demos. "
        "Second, frozen DINOv2 extracts static posture from CLS tokens and motion from patch deltas, using an asymmetric gate that suppresses positive motion only when inverted. "
        "Third, one reused target ratio, rho equals 0.25, auto-scales lambda_eff so bonus variation tracks 25% of METRA's reward variation. "
        "Finally, this detached bonus enters only the SAC reward while METRA's representation loss stays unchanged."
    )
    add_notes(s3, n3)
    notes_list.append(("Slide 3", n3))

    # =========================================================================
    # SLIDE 4: FINAL RESULTS (1:30–2:10, ~90 words)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Final Results  |  Matched 2M Runs (3 Seeds Each)", "+142% Primary Locomotion & 90% Final-Half Uprightness", 4, "1:30 – 2:10")

    add_rect(s4, 0.55, 1.26, 12.23, 4.45, C_WHITE, C_BORDER, line_pt=1.0, rounded=True)
    add_picture_fit(s4, _FIG_DIR / "slide3m_fig_results.png", 0.65, 1.34, 12.03, 4.28)

    # Bottom clean 2-box summary (separating online vs offline cleanly per Sol B3 & B5!)
    add_rect(s4, 0.55, 5.86, 6.30, 1.06, C_TEAL_LIGHT, C_TEAL, line_pt=1.2, rounded=True)
    add_text(s4, 0.75, 5.95, 5.90, 0.30, "Online 2M Control (Target Red Quadruped, 3/3 Non-Overlapping Seeds)", size=12.5, bold=True, color=C_TEAL)
    add_text(s4, 0.75, 6.26, 5.90, 0.58, "DINOv2 reaches 90.2% final-half upright & 18.2 m displacement (2.4× METRA), beating ratio-matched FrameDiff (57.9% upright, 7.2 m).", size=11.5, color=C_NAVY)

    add_rect(s4, 7.05, 5.86, 5.73, 1.06, C_WHITE, C_BLUE, line_pt=1.2, rounded=True)
    add_text(s4, 7.25, 5.93, 5.33, 0.28, "Cross-Topology (Cheetah) & Offline Quadruped Check", size=12.5, bold=True, color=C_BLUE)
    add_text(s4, 7.25, 6.22, 5.33, 0.64, "Cheetah (online): +13% locomotion vs. METRA (mixed posture/spread).\nOffline (red quad walk vs. tumble): DINOv2 1.000 vs. CLIP 0.660–0.695 AUC.", size=11.0, color=C_SLATE)

    n4 = (
        "[1:30-2:10 | ~92 words]\n"
        "Here are our matched two-million-step results across three seeds per arm. "
        "On the target red quadruped—absent from the source clips—final-half uprightness jumped from 13% for vanilla METRA "
        "and 58% for ratio-matched FrameDiff up to 90% with DINOv2. "
        "Primary locomotion rose 142% over METRA and 52.5% over FrameDiff, with zero seed overlap across all three arms and 2.4 times METRA's net displacement. "
        "Nominal quadruped gained 139%, and cheetah rose 13% with mixed posture and spread. "
        "Separately, on offline red-quadruped walk-versus-tumble clips, DINOv2 hit 1.000 AUC versus CLIP's 0.660 to 0.695."
    )
    add_notes(s4, n4)
    notes_list.append(("Slide 4", n4))

    # =========================================================================
    # SLIDE 5: VISUAL PROOF (2:10–2:40, ~65 words)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Visual Proof", "Example Median-Skill Rollouts: Tumbling vs. Upright Gaits", 5, "2:10 – 2:40")

    add_rect(s5, 0.55, 1.26, 12.23, 4.55, C_WHITE, C_BORDER, line_pt=1.0, rounded=True)
    add_picture_fit(s5, _FIG_DIR / "slide3m_fig_filmstrip_quad.png", 0.65, 1.34, 12.03, 4.38)

    add_rect(s5, 0.55, 5.95, 12.23, 0.96, C_TEAL_LIGHT, C_TEAL, line_pt=1.2, rounded=True)
    add_text(
        s5, 0.78, 6.06, 11.78, 0.74,
        "Example median-skill rollouts (seed 0, skill #16/32): METRA flips onto its back (up = -0.99 / -0.95); DINOv2 walks upright (up = 0.97–1.00).\nAggregate 3-seed result on the target quadruped: median endpoint dispersion rose from 9.9 m (METRA) and 9.1 m (FrameDiff) to 21.6 m (DINOv2).",
        size=12.5, bold=True, color=C_NAVY,
    )

    n5 = (
        "[2:10-2:40 | ~65 words]\n"
        "Visually, the difference is immediate. These are example median-skill rollouts from seed zero—not cherry-picked best skills. "
        "On the left, vanilla METRA flips onto its back on both the nominal and unseen red quadruped. "
        "On the right, our DINOv2-guided policies stay upright and walk cleanly across the floor. "
        "Across all three seeds on the target quadruped, median endpoint dispersion rose from 9.9 meters to 21.6 meters."
    )
    add_notes(s5, n5)
    notes_list.append(("Slide 5", n5))

    # =========================================================================
    # SLIDE 6: TAKEAWAYS & SCOPE (2:40–3:00, ~45 words)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, C_NAVY)
    add_rect(s6, 0, 0, 0.24, 7.5, C_TEAL)
    add_rect(s6, 0.24, 0, 13.093, 0.08, C_TEAL_BRIGHT)

    add_text(s6, 0.85, 0.72, 11.5, 0.35, "SUMMARY  |  2:40 – 3:00", size=12, bold=True, color=C_TEAL_BRIGHT)
    add_text(s6, 0.85, 1.12, 11.5, 0.72, "Takeaways & Next Steps", size=38, bold=True, color=C_WHITE)

    takeaways = [
        ("01", "8 source clips train 90% upright locomotion on a new quadruped",
         "Zero target preference labels or demos: +142% primary locomotion & 2.4× displacement over METRA; 90% vs. 58% final-half upright over ratio-matched FrameDiff."),
        ("02", "Pretrained DINOv2 geometry & auto-scaled rewards work together",
         "Offline on unseen red-quadruped walk vs. tumble, DINOv2 hits 1.000 AUC vs. CLIP's 0.660–0.695. Reusing one target ratio (ρ = 0.25) removes manual λ tuning."),
        ("03", "Clear cross-topology boundary & concrete next steps",
         "Cheetah locomotion rose +13% with mixed posture and spread (camera/topology effects remain hypotheses). Next: untouched holdout morphology & static/motion ablations."),
    ]
    for i, (num, head, sub) in enumerate(takeaways):
        y0 = 2.15 + i * 1.48
        add_rect(s6, 0.85, y0, 0.84, 1.05, C_TEAL, rounded=True)
        add_text(s6, 0.85, y0 + 0.22, 0.84, 0.60, num, size=24, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_text(s6, 1.90, y0 + 0.04, 10.55, 0.42, head, size=18.5, bold=True, color=C_WHITE)
        add_text(s6, 1.90, y0 + 0.48, 10.55, 0.62, sub, size=13.0, color=RGBColor(0xCB, 0xD5, 0xE1))

    add_text(s6, 0.85, 6.72, 11.5, 0.38, "Thank you — happy to take questions & play live side-by-side rollout videos!", size=13, bold=True, color=C_TEAL_BRIGHT)

    n6 = (
        "[2:40-3:00 | ~45 words]\n"
        "To wrap up: a frozen DINOv2 scorer from eight source clips—paired with one target ratio, rho equals 0.25—"
        "reaches 90% final-half upright locomotion on an unseen quadruped, beating both vanilla METRA and ratio-matched FrameDiff. "
        "Next, we will test an untouched holdout morphology and run static-versus-motion ablations. Thank you!"
    )
    add_notes(s6, n6)
    notes_list.append(("Slide 6", n6))

    prs.save(str(_OUT_PPTX))
    total_words = sum(len(n.split("\n", 1)[1].split()) for _, n in notes_list)
    print(f"Saved 3-min deck: {_OUT_PPTX} | Total spoken script words: {total_words}")
    for lbl, n in notes_list:
        w = len(n.split("\n", 1)[1].split())
        print(f"  {lbl}: {w} words")
    return _OUT_PPTX


if __name__ == "__main__":
    build_3min_deck()
