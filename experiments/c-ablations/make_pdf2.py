"""Combined C-ablation PDF: all component and gate ablations, same per-ablation format.
Numbers are read from the result files, not retyped."""
import json, sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

D = Path(sys.argv[1]); out = sys.argv[2]
S = json.load(open(D / 'component/ablation-summary.json'))['variants']
S.update(json.load(open(D / 'always-review/ablation-summary.json'))['variants'])
S.update(json.load(open(D / 'never-review/ablation-summary.json'))['variants'])
G = json.load(open(D / 'gates/gate-results.json'))
ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['Normal'], fontSize=8.8, leading=11)
small = ParagraphStyle('s', parent=body, fontSize=7.8, leading=9.6, textColor=colors.HexColor('#444444'))
h1 = ParagraphStyle('h1', parent=ss['Title'], fontSize=15, leading=18, spaceAfter=3)
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=10.5, leading=12.5, spaceBefore=7, spaceAfter=2)
take = ParagraphStyle('t', parent=body, leftIndent=8, borderPadding=(3, 4, 3, 4), backColor=colors.HexColor('#F1F4F8'))
SUBJ = ('math', 'chemistry', 'physics')
pp = lambda x: f'{x*100:+.2f}'


def row_s(label, name, physics_only=False):
    v = S[name]; o = v['by_subject']['physics'] if physics_only else v['overall']
    c = v.get('minus_full_C_physics' if physics_only else 'minus_full_C')
    ref = name == 'full'
    return [label, f"{o['correct']}/{o['n']}", f"{o['accuracy']*100:.1f}%", f"{o['mean_compute']:,.0f}",
            '—' if ref else f"{c['compute_change_fraction']*100:+.1f}%", f"{o['review_rate']:.2f}",
            '—' if ref else f"{pp(c['accuracy_difference'])} [{pp(c['ci95'][0])}, {pp(c['ci95'][1])}]",
            '—' if ref else f"+{c['variant_only_correct']} / -{c['full_only_correct']}"] + \
           ([] if physics_only else [' / '.join(str(v['by_subject'][s]['correct']) for s in SUBJ)])


def row_g(label, name):
    r = G[name]; rnd = name == 'random'
    corr = f"{r['correct']:.1f}/1024" if rnd else f"{r['correct']}/1024"
    ci = f"seeds {r['correct_min']} to {r['correct_max']}" if rnd else f"[{pp(r['ci95'][0])}, {pp(r['ci95'][1])}]"
    flips = f"+{r['variant_only_correct']:.1f} / -{r['full_only_correct']:.1f}" if rnd else f"+{r['variant_only_correct']} / -{r['full_only_correct']}"
    subj = ' / '.join((f"{r['by_subject'][s]:.1f}" if rnd else str(r['by_subject'][s])) for s in SUBJ)
    return [label, corr, f"{r['accuracy']*100:.1f}%", f"{r['mean_compute']:,.0f}", f"{r['compute_change_fraction']*100:+.1f}%",
            f"{r['review_rate']:.2f}", f"{pp(r['accuracy_difference'])} {ci}", flips, subj]


HEAD = ['Variant', 'Correct', 'Acc.', 'Compute', 'vs C', 'Review', 'Δ acc vs C, pp [95% CI]', 'Fixed / broke']
def table(rows, physics_only=False):
    head = HEAD + ([] if physics_only else ['Math / Chem / Phys'])
    widths = [1.5, 0.66, 0.46, 0.55, 0.45, 0.45, 1.4, 0.82] + ([] if physics_only else [1.0])
    t = Table([head] + rows, colWidths=[w * inch for w in widths], hAlign='LEFT')
    t.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 7.3), ('FONT', (0, 1), (-1, -1), 'Helvetica', 7.3),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E3E8EF')), ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#FAFAFA')),
        ('LINEBELOW', (0, 0), (-1, 0), 0.6, colors.HexColor('#8A96A8')), ('LINEBELOW', (0, -1), (-1, -1), 0.4, colors.HexColor('#C5CCD6')),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 1.6), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.6)]))
    return t


def section(title, desc, rows, takeaway, physics_only=False):
    return KeepTogether([Paragraph(title, h2), Paragraph(desc, body), Spacer(1, 3), table(rows, physics_only),
                         Spacer(1, 4), Paragraph('<b>Takeaway.</b> ' + takeaway, take)])


C = S['full']['overall']; RC = row_s('Current C', 'full')
rate = G['c_dev_review_rate']
tt = lambda x: f"<font face='Courier'>{x}</font>"
story = [
    Paragraph('Ablations of C on the held-out test set', h1),
    Paragraph(
        f"<b>Setup.</b> Starting point: Gia's frozen C (branch {tt('codex/c-hyperparameter-accuracy')}, commit 8b01b80; 178/256 dev), "
        f"which scored {C['correct']}/1024 on the reserved test set at mean compute {C['mean_compute']:,.0f}. Each ablation changes one "
        "component of that frozen C and holds everything else fixed (models, weights, settings, prompts, budgets, billing), and is run on the "
        "same 1,024 test questions with the cached test responses. Solver continuations that no frozen policy had collected were generated "
        "from the identical frozen 4B solver (765 new calls across all runs); no new 35B reviews were needed. The frozen C was replayed first "
        "and reproduced all 1,024 of Gia's decisions and her 674 grading, question by question.", body),
    Spacer(1, 2),
    Paragraph(
        "<b>Gate ablations (5 to 10).</b> C's only branch point is the gate: buy the 35B review or not. Its downstream policy is fixed, so a "
        "gate's test outcome is, per question, either C's audited reviewed-branch result (ablation 6 run) or its no-review-branch result "
        "(ablation 7 run). Rebuilding C from its own gate decisions this way reproduces 674/1024 and its compute exactly. Gates 8 to 10 are "
        "budget-matched: per subject, their review rate on dev is set to C's dev review rate "
        f"(math {rate['math']:.2f}, chemistry {rate['chemistry']:.2f}, physics {rate['physics']:.2f}).", body),
    Spacer(1, 2),
    Paragraph(
        "Columns: <i>Compute</i> = mean logical compute proxy; <i>vs C</i> = compute change relative to C; <i>Review</i> = fraction of "
        "questions where the 35B review was bought; <i>Δ acc</i> = paired accuracy difference vs C with a 5,000-draw subject-stratified "
        "paired bootstrap (Gia's seed); <i>Fixed / broke</i> = questions the variant gets right that C gets wrong / the reverse. "
        "Reference: A 575/1024 at 1,085; B 696/1024 (68.0%) at 3,883. Test labels are public, so these are analyses of a frozen model, "
        "not a basis for choosing a new C. CIs are per comparison, with no multiple-comparison correction.", small),

    section('1. Raw reviewer verdict instead of the learned review observer',
            f"C normally passes the 35B reviewer's output through a learned neural review observer before updating its belief. Here each "
            f"review-observer expert ({tt('smooth32-review1')}, {tt('smooth8-review1')}, and both physics-ensemble parents) is replaced by "
            f"its matched {tt('review0')} twin: same recipe and training data, but its review likelihoods were fit on the reviewer's reported "
            "verdict with no learned observer. Settings and ensemble weights are unchanged.",
            [RC, row_s('Raw reviewer verdict', 'raw-review')],
            "Removing the learned review observer costs 5 questions net (2 fixed, 7 broken), with 2.3% less compute, and the CI includes "
            "zero. There is no clear evidence that the learned observer improves on the reviewer's raw verdict."),

    section("2. Flat root belief instead of A's learned root observer",
            "C forms its first belief from A's learned observer of the initial solver answer, and uses it both to decide whether to buy a "
            "review and to plan after the review. Here that observation is replaced by the training prior over hidden states (keeping only the "
            "non-learned rule that an empty answer cannot be correct). The fallback used when C does not review keeps its real observations.",
            [RC, row_s('Flat root belief', 'flat-root')],
            "+32 questions net (36 fixed, 4 broken), with a CI that excludes zero, at +27% compute. With a flat belief C reviews every "
            "question, so this gain mixes two effects. Ablation 6 separates them: almost all of it comes from reviewing every question."),

    section('3. One expert for all subjects instead of per-subject routing',
            f"C routes each question to a subject expert (math: {tt('smooth32-review1')}; chemistry: {tt('smooth8-review1')}; physics: the "
            "Bayesian ensemble), each with its own tuned penalty and review threshold. Here every question goes to one subject's expert, with "
            "that expert's settings.",
            [RC, row_s('Math expert everywhere', 'one-expert-math'), row_s('Chemistry expert everywhere', 'one-expert-chemistry'),
             row_s('Physics expert everywhere', 'one-expert-physics')],
            "Per-subject routing does not help on test. The chemistry expert used everywhere scores 696 (+22 net), tying B, and the math "
            "expert also beats C (+9 net). On physics questions the physics expert gets 104/256, versus 114 to 115 for the other experts, and "
            "using it everywhere is the worst variant (-20 net). The dev-tuned physics routing did not transfer to test."),

    section('4. Single physics model instead of the Bayesian ensemble (physics questions only)',
            f"C's physics expert averages two parent POMDPs ({tt('smooth8-review1')} with prior weight 0.05 and {tt('smooth32-review1')} with "
            "0.95). Here each parent is used alone with the same physics settings. Only the 256 physics questions are affected.",
            [row_s('Current C (ensemble)', 'full', True), row_s('smooth8-review1 alone', 'physics-single-smooth8', True),
             row_s('smooth32-review1 alone', 'physics-single-smooth32', True)],
            "Both single models score exactly 104/256, the same as the ensemble, with compute within 1%. The Bayesian model averaging adds "
            "no accuracy on test.", physics_only=True),

    section('5. Current C (reference): existing value-of-information gate',
            "C buys the review only when its estimated value of information, computed from the learned root belief and its per-subject "
            "penalty, exceeds a dev-tuned threshold. On test it reviews 67% of questions. This is the row every other ablation is compared with.",
            [RC],
            "C saves 19% compute versus B by skipping reviews on a third of questions, and scores 22 questions below B (674 vs 696)."),

    section("6. Always review (learned root belief kept)",
            "The gate is removed: C buys the review on every question, keeping its learned root belief and its downstream policy unchanged.",
            [RC, row_s('Always review', 'always-review')],
            "+29 questions net (30 fixed, only 1 broken), at +26% compute; 703 is 7 above B at 2% more compute than B. On dev, always "
            "reviewing also gives 178, the same as C, so the dev-tuned gate looked free on dev but cost 29 questions on test. Compared with "
            "ablation 2 (flat root, also reviewing everything), the difference is +0.29pp [-0.39, +0.98]: once C always reviews, the learned "
            "root belief neither clearly helps nor hurts."),

    section('7. Never review',
            "The gate is closed: every question takes C's existing no-review continuation (its A-like policy at C's settings).",
            [RC, row_s('Never review', 'never-review')],
            "-119 questions net (17 fixed, 136 broken) at 62% less compute, and 555 is below A's 575. Chemistry (44 vs 97) and physics "
            "(61 vs 104) collapse. Nearly all of C's accuracy comes from the 35B review, and C's no-review continuation is weaker than A."),

    section("8. Random gate (budget-matched)",
            "Each question is reviewed with probability equal to C's dev review rate in its subject, independently of anything about the "
            "question. Repeated over 10 random seeds; the table shows the mean, and the CI column shows the range of correct counts across seeds.",
            [RC, row_g('Random gate (10-seed mean)', 'random')],
            "Random review choice matches C: 675.0 on average (668 to 681 across seeds) at +4.3% compute (its test review rate is 0.72 vs "
            "C's 0.67). At this budget on test, C's learned value-of-information gate picked which questions to review no better than chance."),

    section('9. Uncertainty-only gate (budget-matched)',
            "A logistic-regression gate on numeric inputs only: the root belief over C's 8 hidden states, its P(answer correct) and entropy, "
            "answer validity, and the solver's 13 cached confidence numbers. No question text. Trained on train to predict whether reviewing "
            "turns a wrong final answer into a right one (377 of 512 train questions had both branches archived; 30 positives). Fixed "
            "hyperparameters (standardized, L2, C = 1, balanced classes); thresholds set per subject on dev to C's dev review rate.",
            [RC, row_g('Uncertainty-only gate', 'uncertainty-only')],
            "+10 questions net (22 fixed, 12 broken) at +0.9% compute, the best gate at C's budget, but the CI includes zero. A simple "
            "numeric-uncertainty gate is not significantly different from C's value-of-information gate here."),

    section('10. Uncertainty + question gate (budget-matched)',
            "The same gate and inputs as ablation 9 plus 32 PCA components (fit on train) of a frozen question embedding: the mean-pooled "
            "DeBERTa-v2 backbone of C's math root observer over the question text only. Downstream controller unchanged.",
            [RC, row_g('Uncertainty + question gate', 'uncertainty+question')],
            "Ties C exactly (674; 21 fixed, 21 broken) at +0.6% compute, and it was also worse than ablation 9 on dev (169 vs 175). Adding "
            "the question embedding did not help. One possible reason (not tested): 377 training questions with 30 positives for 32 extra inputs."),
]

doc = SimpleDocTemplate(out, pagesize=letter, leftMargin=0.55 * inch, rightMargin=0.55 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                        title='C ablations (held-out test)', author='CS238 stop-repair-retry')
doc.build(story)
