"""Build a dense, tight, zero-waste 48x36-inch academic conference poster (.pptx) for CS1952A."""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


_THIS_DIR = Path(__file__).resolve().parent
_FIG_DIR = _THIS_DIR / "artifacts" / "oscar_results" / "figures"
_OUT_PPTX = _THIS_DIR / "CS1952A_Visual_Preference_Transfer_Poster.pptx"

C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_NAVY_MID = RGBColor(0x1E, 0x29, 0x3B)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_DARK = RGBColor(0x06, 0x5F, 0x46)
C_TEAL_LIGHT = RGBColor(0xF0, 0xFD, 0xFA)
C_TEAL_BRIGHT = RGBColor(0x5E, 0xEA, 0xD4)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
C_AMBER_BRIGHT = RGBColor(0xFB, 0xBF, 0x24)
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
C_BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_RED_LIGHT = RGBColor(0xFE, 0xF2, 0xF2)
C_SLATE = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_BG = RGBColor(0xEB, 0xF0, 0xF5)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_BODY = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_col, line_col=None, line_pt=1.5, rounded=False, radius=0.03):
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
        sh.adjustments[0] = radius
    return sh


def add_text(slide, x, y, w, h, text, size=20, bold=False, color=C_NAVY, align=PP_ALIGN.LEFT, vcenter=False, line_spacing=1.15, space_after=5):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if vcenter:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if idx < len(lines) - 1:
            p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name = FONT_BODY
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=19.5, space_after=10, bullet_col=C_TEAL, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, rest) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        for txt, bld, col in (("▪ ", True, bullet_col), (lead, True, C_NAVY), (rest, False, C_SLATE)):
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_BODY
            r.font.size = Pt(size)
            r.font.bold = bld
            r.font.color.rgb = col
    return tb


def add_section_card(slide, x, y, w, h, title, accent_col=C_TEAL):
    add_rect(slide, x, y, w, h, C_WHITE, C_BORDER, line_pt=2.0, rounded=True, radius=0.012)
    add_rect(slide, x, y, w, 0.88, accent_col, None, rounded=False)
    add_text(slide, x + 0.24, y + 0.08, w - 0.48, 0.72, title, size=25.0, bold=True, color=C_WHITE, vcenter=True)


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


def build_poster() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(48.0)
    prs.slide_height = Inches(36.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)

    # =========================================================================
    # TOP COMPACT HEADER BANNER (y = 0.0 .. 3.85 in)
    # =========================================================================
    add_rect(slide, 0, 0, 48.0, 3.72, C_NAVY)
    add_rect(slide, 0, 3.72, 48.0, 0.14, C_TEAL_BRIGHT)
    add_rect(slide, 0, 0, 0.34, 3.72, C_TEAL)

    add_text(slide, 0.78, 0.28, 28.0, 0.46, "CS1952A FINAL PROJECT  |  RESEARCH POSTER", size=20.5, bold=True, color=C_TEAL_BRIGHT)
    add_text(
        slide, 0.78, 0.78, 28.4, 1.48,
        "Visual Preference Transfer for Unsupervised Skill Discovery",
        size=58, bold=True, color=C_WHITE, line_spacing=1.05, vcenter=True,
    )
    add_text(
        slide, 0.78, 2.32, 28.4, 1.10,
        "Steering State-Normalized METRA with 8 Source Videos, Frozen DINOv2 & Auto-Scaled Rewards",
        size=26.5, color=RGBColor(0xCB, 0xD5, 0xE1), vcenter=True,
    )

    # 4 Tight KPI Stat Pills on Right (x = 29.55 .. 47.55, w = 4.30 each, gap = 0.26)
    kpis = [
        ("90.2%", "Final-Half Upright", "Red quad: vs 13.1% METRA / 57.9% FD", C_TEAL_BRIGHT),
        ("+142%", "Primary Movement", "Red quad: vs METRA (+52.5% vs FD)", C_TEAL_BRIGHT),
        ("1.000", "Walk vs. Tumble AUC", "Red quad rollout (CLIP 0.66–0.70)", RGBColor(0x93, 0xC5, 0xFD)),
        ("8 Clips", "Source Scorer Only", "No target preference labels to fit scorer", C_AMBER_BRIGHT),
    ]
    for idx, (big, lbl, sub, col) in enumerate(kpis):
        px = 29.55 + idx * 4.54
        add_rect(slide, px, 0.38, 4.32, 2.98, C_NAVY_MID, col, line_pt=2.4, rounded=True, radius=0.08)
        add_text(slide, px + 0.08, 0.48, 4.16, 1.32, big, size=50, bold=True, color=col, align=PP_ALIGN.CENTER, vcenter=True)
        add_text(slide, px + 0.08, 1.78, 4.16, 0.56, lbl, size=19.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_text(slide, px + 0.08, 2.38, 4.16, 0.84, sub, size=14.8, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER, line_spacing=1.12)

    # =========================================================================
    # COLUMN 1 (LEFT: x = 0.45, w = 15.60)
    # =========================================================================
    c1_x, c1_w = 0.45, 15.60

    # --- Card 1A: Motivation & Experimental Setup (y = 4.12 .. 12.65, h = 8.53) ---
    add_section_card(slide, c1_x, 4.12, c1_w, 8.53, "1. MOTIVATION, FAILURE MODES & TRANSFER SETUP", accent_col=C_RED)

    # Left half: 3 concise failure bullets + exact embodiment-specific metric definitions
    add_bullets(
        slide, c1_x + 0.22, 5.14, 7.95, 5.18,
        [
            ("Unguided METRA: ", "Maximizes temporal state reach with no posture preference — unseen red quadrupeds stay upright only 13.1% of the final half (flip & slide)."),
            ("RGB Classifiers (DoDont): ", "Overfit source appearance; multiplicative weighting w·r_M flips preference order whenever intrinsic r_M < 0."),
            ("Motion-Only (FrameDiff) & Fixed λ: ", "Rewards fast inverted flailing (0.316 AUC on speed-filtered flipped cheetah); fixed raw λ breaks across scorers and robots."),
        ],
        size=20.4, space_after=13, bullet_col=C_RED,
    )
    add_rect(slide, c1_x + 0.24, 10.30, 7.90, 2.12, C_BG, C_BORDER, line_pt=1.5, rounded=True, radius=0.07)
    add_text(
        slide, c1_x + 0.38, 10.36, 7.62, 2.00,
        "Protocol & Metrics (2M State-Norm METRA, 3 Seeds / Arm):\n"
        "• Quadruped primary: upright-weighted horizontal movement score.\n"
        "• Cheetah primary: |running speed| / 10, clipped to [0, 1] (uprightness separate).",
        size=18.2, bold=False, color=C_NAVY, line_spacing=1.20, vcenter=True,
    )

    # Right half: Source -> Target Morphology Transfer Graphic
    add_picture_fit(slide, _FIG_DIR / "poster_fig_setup.png", c1_x + 8.28, 5.10, 7.12, 7.34)

    # --- Card 1B: Clear Dual-Stream Method Flowchart (y = 12.98 .. 35.25, h = 22.27) ---
    add_section_card(slide, c1_x, 12.98, c1_w, 22.27, "2. METHOD: DUAL-STREAM FROZEN DINOv2 & AUTO-SCALED COUPLING", accent_col=C_TEAL)
    add_picture_fit(slide, _FIG_DIR / "poster_fig_method_v2.png", c1_x + 0.20, 13.98, c1_w - 0.40, 17.75)

    # Bottom 2 crisp mechanism pills (y = 31.86 .. 34.98, h = 3.12)
    pill_w = (c1_w - 0.68) / 2.0
    add_rect(slide, c1_x + 0.24, 31.88, pill_w, 3.10, C_TEAL_LIGHT, C_TEAL, line_pt=1.8, rounded=True, radius=0.06)
    add_text(slide, c1_x + 0.38, 31.96, pill_w - 0.28, 0.48, "Why Detached Additive Beats Multiplicative", size=19.2, bold=True, color=C_TEAL_DARK)
    add_text(
        slide, c1_x + 0.38, 32.46, pill_w - 0.28, 2.42,
        "Under multiplicative shaping w·r_M, negative intrinsic rewards r_M < 0 invert preference ordering (penalizing higher w). "
        "Detached additive r_SAC = sg(r_M + λ_eff·s_t) stays monotonic across all signs of r_M while leaving METRA's φ_θ & dual λ loss untouched.",
        size=17.8, color=C_NAVY, line_spacing=1.18,
    )

    p2_x = c1_x + 0.24 + pill_w + 0.20
    add_rect(slide, p2_x, 31.88, pill_w, 3.10, C_AMBER_LIGHT, C_AMBER, line_pt=1.8, rounded=True, radius=0.06)
    add_text(slide, p2_x + 0.14, 31.96, pill_w - 0.28, 0.48, "Shared ρ = 0.25 Automatically Computes λ_eff", size=19.2, bold=True, color=RGBColor(0x92, 0x40, 0x0E))
    add_text(
        slide, p2_x + 0.14, 32.46, pill_w - 0.28, 2.42,
        "One shared ratio ρ = 0.25 was used across all runs, with λ_eff computed automatically per minibatch (mean / final):\n"
        "• FrameDiff (Red): 0.174 / 0.212  |  DINOv2 (Red): 0.352 / 0.416\n"
        "• DINOv2 (Nom): 0.358 / 0.462  |  DINOv2 (Cheetah): 0.542 / 0.648",
        size=17.0, color=C_NAVY, line_spacing=1.22,
    )

    # =========================================================================
    # COLUMN 2 (CENTER HERO: x = 16.40, w = 17.25)
    # =========================================================================
    c2_x, c2_w = 16.40, 17.25

    # --- Card 2A: Complete Online 2M Results Across All 3 Robots (y = 4.12 .. 24.75, h = 20.63) ---
    add_section_card(slide, c2_x, 4.12, c2_w, 20.63, "3. MATCHED 2M ONLINE RESULTS ACROSS ALL 3 ROBOTS (3 SEEDS / ARM)", accent_col=C_NAVY)
    add_picture_fit(slide, _FIG_DIR / "poster_fig_results.png", c2_x + 0.22, 5.10, c2_w - 0.44, 7.15)

    # Full 7-row (1 header + 6 data) quantitative table — ZERO blank waste!
    rows, cols = 7, 6
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(c2_x + 0.26), Inches(12.38), Inches(c2_w - 0.52), Inches(9.55))
    tbl = tbl_shape.table
    col_widths = [4.45, 3.22, 2.68, 2.30, 2.18, 1.90]
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    table_data = [
        ["Robot & Method (mean ± across-seed SD, n=3)", "Primary Score*", "Final-Half Upright", "Net Disp. (m)", "Spread (m)", "Native DMC"],
        ["Nominal Quad — Vanilla METRA", "0.285 ± 0.075", "24.0% ± 12.2%", "6.02 ± 1.93", "8.37 ± 2.56", "0.202"],
        ["Nominal Quad — DINOv2 v2 (ρ=0.25)", "0.681 ± 0.031 (+139%)", "87.0% ± 4.5%", "13.08 ± 1.56", "16.61 ± 2.17", "0.472"],
        ["Unseen Red Quad — Vanilla METRA", "0.315 ± 0.052", "13.1% ± 7.1%", "7.66 ± 0.96", "9.85 ± 0.99", "0.226"],
        ["Unseen Red Quad — FrameDiff (ρ=0.25)", "0.499 ± 0.033 (+58%)", "57.9% ± 5.3%", "7.15 ± 1.13", "9.12 ± 1.50", "0.376"],
        ["Unseen Red Quad — DINOv2 v2 (Ours)", "0.762 ± 0.033 (+142%)", "90.2% ± 5.3%", "18.20 ± 1.86", "21.59 ± 2.90", "0.511"],
        ["Cheetah — METRA → DINOv2 (ρ=0.25)", "0.332 → 0.374 (+13%)", "72.7% → 74.5%", "13.30 → 15.01", "15.58 → 13.80", "0.162 → 0.170"],
    ]
    for r_idx, row in enumerate(table_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_NAVY
                fcol, bld, fsz = C_WHITE, True, 18.2
            elif r_idx == 5:
                cell.fill.fore_color.rgb = RGBColor(0xCC, 0xFB, 0xF1)
                fcol, bld, fsz = C_TEAL_DARK, True, 19.0
            elif r_idx == 2:
                cell.fill.fore_color.rgb = C_TEAL_LIGHT
                fcol, bld, fsz = C_TEAL_DARK, True, 18.4
            elif r_idx == 6:
                cell.fill.fore_color.rgb = C_AMBER_LIGHT
                fcol, bld, fsz = C_NAVY, (c_idx == 0 or c_idx == 1), 18.2
            else:
                cell.fill.fore_color.rgb = C_WHITE if r_idx % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC)
                fcol, bld, fsz = (C_NAVY if c_idx == 0 else C_SLATE), (c_idx == 0), 18.4
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = Inches(0.08)
            tf.margin_right = Inches(0.06)
            tf.margin_top = Inches(0.03)
            tf.margin_bottom = Inches(0.03)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name = FONT_BODY
            run.font.size = Pt(fsz)
            run.font.bold = bld
            run.font.color.rgb = fcol

    # Crisp statistical callout box (y = 22.10 .. 24.48, h = 2.38)
    add_rect(slide, c2_x + 0.26, 22.10, c2_w - 0.52, 2.38, C_TEAL_LIGHT, C_TEAL, line_pt=1.8, rounded=True, radius=0.06)
    add_text(
        slide, c2_x + 0.44, 22.18, c2_w - 0.88, 2.22,
        "• Unseen Red Quad (Strict 3/3 Zero Seed Overlap Across All 3 Arms): Primary [0.25–0.38] < [0.45–0.52] < [0.72–0.80]; Upright [3–19%] < [51–63%] < [84–97%]. DINOv2 yields 2.4× METRA & 2.5× FrameDiff net displacement.\n"
        "• Cheetah (Cross-Topology): 3/3 DINOv2 seeds beat the best METRA seed on |v|/10 ([0.350–0.400] vs [0.321–0.341]), while mean spread decreased by 11.4% and uprightness varied across seeds (59%–88%).",
        size=18.2, bold=True, color=C_NAVY, line_spacing=1.18, vcenter=True,
    )

    # --- Card 2B: Visual Proof — Exact Aspect-Matched 3-Row Filmstrip (y = 25.08 .. 35.25, h = 10.17) ---
    add_section_card(slide, c2_x, 25.08, c2_w, 10.17, "4. VISUAL PROOF: EXAMPLE MEDIAN-RANKED ROLLOUTS (ALL 3 ROBOTS)", accent_col=C_TEAL)
    add_picture_fit(slide, _FIG_DIR / "poster_fig_filmstrip_all3.png", c2_x + 0.22, 26.06, c2_w - 0.44, 6.85)
    add_rect(slide, c2_x + 0.26, 33.04, c2_w - 0.52, 1.98, C_BG, C_BORDER, line_pt=1.5, rounded=True, radius=0.07)
    add_text(
        slide, c2_x + 0.44, 33.10, c2_w - 0.88, 1.86,
        "Seed-0 example median-ranked rollouts (skill #16/32; quadrupeds at t = 1.6, 4.4, 7.2 s; cheetah at t = 0.8, 2.2, 3.6 s): Vanilla METRA flips onto its back on both quadrupeds (up = -0.99 / -0.95); DINOv2 walks upright (up = 0.97–1.00). "
        "On this illustrated cheetah rollout, DINOv2 pitches at 3.6 s (up = -0.35, s = +0.21) and travels less far than METRA; see Card 3 for 3-seed aggregates.",
        size=17.8, bold=True, color=C_NAVY, line_spacing=1.16, vcenter=True,
    )

    # =========================================================================
    # COLUMN 3 (RIGHT: x = 34.00, w = 13.55)
    # =========================================================================
    c3_x, c3_w = 34.00, 13.55

    # --- Card 3A: Offline 4-Scorer Audit, Recolor & Cheetah Diagnostics (y = 4.12 .. 23.05, h = 18.93) ---
    add_section_card(slide, c3_x, 4.12, c3_w, 18.93, "5. OFFLINE 4-SCORER AUDIT & DIAGNOSTICS", accent_col=C_BLUE)
    add_picture_fit(slide, _FIG_DIR / "poster_fig_offline.png", c3_x + 0.20, 5.06, c3_w - 0.40, 11.15)

    add_rect(slide, c3_x + 0.26, 16.32, c3_w - 0.52, 6.46, C_BLUE_LIGHT, C_BLUE, line_pt=1.8, rounded=True, radius=0.05)
    add_bullets(
        slide, c3_x + 0.38, 16.46, c3_w - 0.76, 6.20,
        [
            ("Red Quad Walk vs. Tumble (N=16/regime): ", "DINOv2 reaches 1.000 rollout AUC (frame AUC 0.963, Bal@0 100%, d = +7.32) vs. CLIP 0.660–0.695 (d = +0.63–0.81). Both CLIPs hit 1.000 on Walk vs. Idle, whereas RGB DoDont inverts Idle (0.297)."),
            ("Controlled Torso Recolor (Tan vs. Red, Same Kinematics): ", "Both DINOv2 and FrameDiff retain 1.000 walk-vs-tumble rollout AUC in both colors; DINOv2 mean walk score shifts -0.040 (fusion) / -0.071 (static); CLIP stays 0.625–0.656."),
            ("Speed-Filtered Cheetah Flip Audit (≥1.5 m/s): ", "Despite 0.916 static AUC, flipped pairs average +0.23 fused reward vs. +0.37 upright (evaluating the neg_only gate at mean flipped u_st = -0.185 gives 0.815 vs. +0.799 motion). Posture & spread outcomes remain descriptive."),
        ],
        size=19.2, space_after=14, bullet_col=C_BLUE, line_spacing=1.18,
    )

    # --- Card 3B: Key Takeaways, Scope & Next Steps (y = 23.38 .. 35.25, h = 11.87) ---
    add_section_card(slide, c3_x, 23.38, c3_w, 11.87, "6. KEY TAKEAWAYS, SCOPE & NEXT STEPS", accent_col=C_NAVY)

    takeaways = [
        ("01", "Full DINOv2 v2 package transfers from 8 source clips",
         "With no target preference labels to fit the scorer, the complete package hits 90.2% upright & +142% primary movement on the unseen red quad (+52.5% over ratio-matched FrameDiff)."),
        ("02", "Strong offline separation + shared ρ = 0.25 scaling",
         "Offline audits separate DINOv2 from CLIP, RGB DoDont, and motion-only FrameDiff, while one shared ρ = 0.25 automatically calculates λ_eff across scorers and robots."),
        ("03", "Diagnostic-informed cross-topology boundary on Cheetah",
         "3/3 seeds improve clipped |v|/10 (+13%) with mixed uprightness (59%–88%) and lower spread (-11.4%). Topology vs. side-camera effects remain hypotheses."),
    ]
    for i, (num, head, sub) in enumerate(takeaways):
        ty = 24.44 + i * 2.40
        add_rect(slide, c3_x + 0.26, ty, 0.98, 2.18, C_TEAL, None, rounded=True, radius=0.14)
        add_text(slide, c3_x + 0.26, ty, 0.98, 2.18, num, size=29, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, vcenter=True)
        add_text(slide, c3_x + 1.40, ty - 0.02, c3_w - 1.66, 0.56, head, size=20.4, bold=True, color=C_NAVY)
        add_text(slide, c3_x + 1.40, ty + 0.54, c3_w - 1.66, 1.64, sub, size=18.5, color=C_SLATE, line_spacing=1.16)

    # Dark navy Next Steps & Scope box (y = 31.78 .. 35.02, h = 3.24)
    add_rect(slide, c3_x + 0.26, 31.78, c3_w - 0.52, 3.24, C_NAVY, C_TEAL_BRIGHT, line_pt=2.0, rounded=True, radius=0.06)
    add_text(slide, c3_x + 0.44, 31.88, c3_w - 0.88, 0.48, "NEXT STEPS & PROSPECTIVE VALIDATION", size=20.0, bold=True, color=C_TEAL_BRIGHT)
    add_text(
        slide, c3_x + 0.44, 32.38, c3_w - 0.88, 2.52,
        "1. Prospective evaluation of the frozen DINOv2 v2 recipe on additional quadruped morphologies (disclosing earlier hierarchical DoDont runs).\n"
        "2. Online static-only vs. motion-only & gate ablations to isolate component causality.\n"
        "3. Multi-view camera check on Cheetah to decouple viewpoint from topology.",
        size=18.2, color=C_WHITE, line_spacing=1.18,
    )

    # =========================================================================
    # BOTTOM FOOTER STRIP
    # =========================================================================
    add_text(
        slide, 0.45, 35.34, 47.10, 0.52,
        "CS1952A  |  Visual Preference Transfer for Unsupervised Skill Discovery  |  *Primary score: quadruped = upright-weighted horizontal movement; cheetah = |running speed|/10 clipped to [0, 1].",
        size=16.0, color=C_MUTED, align=PP_ALIGN.CENTER, vcenter=True,
    )

    prs.save(str(_OUT_PPTX))
    print(f"Saved v2 dense 48x36 poster: {_OUT_PPTX}")
    return _OUT_PPTX


if __name__ == "__main__":
    build_poster()
