"""
ieee_style.py — matplotlib figure standard for two-column IEEE-style papers.
Copy this file into the project (or copy the needed functions into the plotting script).

Minimal use:
    from ieee_style import apply_ieee_style, COL2_W, save_all
    apply_ieee_style()                       # two-column width (default)
    fig, axes = plt.subplots(1, 2, figsize=(COL2_W, 3.0))
    ...
    save_all(fig, 'paper_pictures/V-fig_ten_hinh')
"""
import codecs
import logging
import sys
import unicodedata
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ── IEEE figure widths ─────────────────────────────────────────────────────────────
COL1_W = 3.5     # 1 column  = 88.9 mm
COL2_W = 7.16    # 2 columns = full text width

# ── Actual text block of the Ocean Engineering manuscript (cas-dc class, [a4paper,fleqn]) ─
# Measured directly from the document class, NOT an estimate:
#     \textwidth = 494.50888 pt = 6.8425 in | \textheight = 689.4103 pt = 9.5394 in
# A figure exported wider than 6.8425 in is SCALED DOWN by \includegraphics, and the text in
# the figure is scaled by the same factor. This is the easiest thing to miss: the font size declared in
# the script looks valid while the font size WHEN PRINTED is not.
OE_TEXTWIDTH  = 6.8425   # in
OE_TEXTHEIGHT = 9.5394   # in
OE_MIN_PT     = 7.0      # Elsevier: normal text >= 7 pt at the final printed size
OE_MIN_PT_SUB = 6.0      # superscripts/subscripts >= 6 pt
PAD_3D        = 0.06     # minimum padding for 3D figures (see save_all)

# ── Method colour palette (rename/recolour per project, but use ONE dict) ───────
METHOD_COLORS = {
    'baseline' : '#999999',   # grey   — physics baseline / classical reference
    'reference': '#e08214',   # orange — compared method
    'third'    : '#1a9850',   # green  — second compared method
    'proposed' : '#2166ac',   # blue   — proposed method
}

# The ONLY fonts accepted by Elsevier in artwork (Type 1/TrueType).
# Source: elsevier.com/about/policies-and-standards/author/artwork-and-media-
#         instructions/artwork-overview  — section "Font information".
# Fonts outside the list "may be substituted with an Elsevier standard font, and
# that may lead to problems such as missing symbols or overlapping type".
ELSEVIER_FONTS = ('Arial', 'Helvetica', 'Courier', 'Symbol',
                  'Times', 'Times New Roman')


def pick_font(prefs=('Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans',
                     'DejaVu Sans')):
    """Picks the first available sans-serif font; silences findfont warnings.

    WARNS if the selected font is NOT in the Elsevier list. Liberation
    Sans / Nimbus Sans are metric-compatible with Arial (the layout does not shift)
    but have different font names, so the submitted PDF may still have its fonts substituted. Use
    them for previews only; submission figures must be rendered on a machine WITH Arial.
    """
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for p in prefs:
        if p in avail:
            if p not in ELSEVIER_FONTS:
                print(f'  [!] CANH BAO FONT: dang dung "{p}" — KHONG nam trong '
                      f'danh sach Elsevier {ELSEVIER_FONTS}.\n'
                      f'      Hinh xuat ra chi de xem thu. Chay lai script tren '
                      f'may co Arial truoc khi nop bai.')
            return p
    return 'sans-serif'

def mathtext_same_as_text(fontname):
    """rcParams so that mathtext ($...$) uses EXACTLY the text font, not STIX.

    Reason: 'stixsans' embeds STIXGeneral/STIXNonUnicode in the PDF, while
    Elsevier only accepts Arial (or Helvetica), Courier, Symbol,
    Times (or Times New Roman) in artwork and warns that fonts outside the
    list "may be substituted", leading to missing symbols or overlapping text.
    Setting fontset='custom' and pointing every variant to the sans font in use
    draws the math symbols in Arial — compliant, and no more style mismatch
    between symbols (STIX serif) and axis labels (Arial sans).
    """
    return {
        'mathtext.fontset': 'custom',
        'mathtext.rm': fontname,
        'mathtext.it': f'{fontname}:italic',
        'mathtext.bf': f'{fontname}:bold',
        'mathtext.sf': fontname,
        'mathtext.tt': fontname,
        # \mathcal{...}: KHONG duoc tro ve font sans — chu 'P' cua Arial khong
        # phai chu thao, nen $\mathcal{P}$ se ra 'P' nghieng thuong, lech han voi
        # ky hieu \mathcal{P} trong than bai va trung hinh dang voi P_MUSIC.
        # STIXNonUnicode chua dung glyph chu thao o vi tri 'P' -> chi nhung THEM
        # mot subset ~1 glyph, moi ky hieu toan con lai van la Arial.
        'mathtext.cal': 'STIXNonUnicode:italic',
        # \mathbfit{...} without its own entry would fall back to DejaVu Sans BoldOblique
        # and end up in the PDF — declared explicitly to keep all text in one font family.
        'mathtext.bfit': f'{fontname}:italic:bold',
        'mathtext.default': 'it',
    }


def apply_ieee_style(columns=2):
    """Standard rcParams: columns=2 (font 9, default) or columns=1 (font 7)."""
    _font = pick_font()
    base = {
        'font.family': _font,
        **mathtext_same_as_text(_font),
        'figure.dpi': 150,
        # Embed TrueType fonts (Type 42) instead of the default Type 3 — many
        # publishers reject PDF/EPS files containing Type 3; svg.fonttype='none' keeps
        # text as text so that it can be edited in Inkscape/Illustrator.
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    }
    if columns == 2:
        base.update({
            'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
            'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
            'legend.fontsize': 9, 'axes.linewidth': 0.8,
        })
    else:
        base.update({
            'font.size': 7, 'axes.titlesize': 8, 'axes.titleweight': 'bold',
            'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
            'legend.fontsize': 7, 'axes.linewidth': 0.6,
        })
    plt.rcParams.update(base)

def finalize_legend_top(fig, axes_list, handles, ncol=None, rect_top=0.92):
    """Common legend anchored RIGHT above the top of the panels (no gap):
    tight_layout leaves room at the top → measures the actual top (including titles) → places the legend.

    ncol : number of legend columns; default = number of handles (one row). Pass a smaller value
           when there are many entries so that the legend wraps to several rows instead of overflowing.
    """
    fig.tight_layout(rect=(0, 0, 1, rect_top))
    fig.canvas.draw()
    r   = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(a.get_tightbbox(r).transformed(inv).y1 for a in axes_list)
    fig.legend(handles=handles, ncol=ncol or len(handles), loc='lower center',
               bbox_to_anchor=(0.5, top + 0.01), frameon=False,
               borderpad=0.15, columnspacing=1.3, handlelength=1.4,
               handletextpad=0.4)

def check_print_fonts(fig, box_w=OE_TEXTWIDTH, box_h=None, pad=0.01, name=''):
    """Scans EVERY text object in the figure and reports the SMALLEST printed font size.

    Scans the actual text objects instead of reading rcParams, because many scripts override the font
    size locally (fontsize=7 in ax.set_xlabel...) — reading rcParams would miss them.
    """
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())     # inch
    w, h = bb.width + 2 * pad, bb.height + 2 * pad
    scale = box_w / w
    if box_h:
        scale = min(scale, box_h / h)
    pts = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
           if t.get_text().strip()]
    if not pts:
        return scale
    lo = min(pts) * scale
    flag = 'DAT' if lo >= OE_MIN_PT else f'VI PHAM (<{OE_MIN_PT:g} pt)'
    print(f'  [{name or path_hint(fig)}] xuat {w:.2f} x {h:.2f} in -> in ra '
          f'{w*scale:.2f} x {h*scale:.2f} in (he so {scale:.4f}) | '
          f'chu nho nhat {min(pts):.1f} pt -> {lo:.2f} pt  {flag}')
    return scale


def path_hint(_fig):
    return 'figure'


def save_all(fig, path_stem, pdf=True, pad=0.01, box_w=OE_TEXTWIDTH, box_h=None):
    """Exports ALL THREE formats with the same name: PNG 600 dpi + SVG + vector PDF, bbox tight.

    Exporting one format short and adding it later is a source of version mismatch between
    files; therefore pdf is ON by default (set pdf=False only when really not needed).

    pad=0.01 instead of the matplotlib default 0.1: 0.1 in ON EACH SIDE makes the file
    0.2 in wider, and that excess forces the layout to scale the figure down and pulls the printed font
    size down — exactly these 0.2 in made some figures fall below 7 pt.

    EXCEPTION for 3D figures: get_tightbbox() of mplot3d does NOT include the 3D axis labels, so
    the tight box is too small and the labels (r (km), z_s (m)) are clipped. The former default pad
    of 0.1 accidentally hid this bug. Therefore, if the figure has a 3D axis, pad is raised
    automatically to at least PAD_3D instead of relying on the user to remember.

    check_print_fonts is always run before writing the files, so it is immediately known whether the figure meets
    the 7 pt threshold of Elsevier.
    """
    if any(getattr(a, 'name', '') == '3d' for a in fig.axes):
        pad = max(pad, PAD_3D)
    check_print_fonts(fig, box_w=box_w, box_h=box_h, pad=pad,
                      name=path_stem.replace('\\', '/').split('/')[-1])
    fig.savefig(path_stem + '.png', dpi=600, bbox_inches='tight', pad_inches=pad)
    fig.savefig(path_stem + '.svg', bbox_inches='tight', pad_inches=pad)
    if pdf:
        fig.savefig(path_stem + '.pdf', bbox_inches='tight', pad_inches=pad)

# ── Default suggestions for graphic details (used when plotting) ─────────────────────────
ERRORBAR_KW = dict(fmt='none', ecolor='black', elinewidth=0.8, capsize=2.5)
MARKER_KW   = dict(ms=4.5, markeredgecolor='white', markeredgewidth=0.6)
CI_ALPHA    = 0.15   # fill_between for confidence bands
GRID_ALPHA  = 0.3


# ── Console output when the console does not use UTF-8 (Windows + pipes) ──────────
# PowerShell:  python -u script.py 2>&1 | tee x.log  → Python's stdout is
# a pipe and uses the ANSI code page of the machine (e.g. cp1251), which cannot encode
# non-ASCII characters: the first such print stops the script with UnicodeEncodeError. (In
# PyCharm or on Linux stdout is UTF-8, so this does not happen.) When stdout/stderr
# is NOT UTF-8, they are switched to ASCII and every non-ASCII character is printed in
# ASCII form ('é' → 'e', 'λ' → 'lambda'), so the log is readable with any
# code page. Only screen/log output is changed; result files (.txt, figures) are unchanged.
_ASCII_MAP = {
    'đ': 'd', 'Đ': 'D', '—': '-', '–': '-', '−': '-', '…': '...',
    '“': '"', '”': '"', '‘': "'", '’': "'", '←': '<-', '→': '->',
    '≤': '<=', '≥': '>=', '≈': '~', '±': '+/-', '×': 'x', '·': '*',
    '√': 'sqrt', '°': ' deg', '∈': ' in ', 'α': 'alpha', 'β': 'beta',
    'γ': 'gamma', 'δ': 'delta', 'Δ': 'Delta', 'η': 'eta', 'κ': 'kappa',
    'λ': 'lambda', 'μ': 'mu', 'µ': 'u', 'σ': 'sigma', 'ω': 'omega',
    'π': 'pi', '✅': '[OK]', '⚠': '[!]',
}


def _ascii_fallback(err):
    """Encoding-error handler: replaces unencodable characters with the nearest ASCII form
    (accents removed via NFKD; symbols via _ASCII_MAP; otherwise '?')."""
    if not isinstance(err, UnicodeEncodeError):
        raise err
    out = []
    for ch in err.object[err.start:err.end]:
        rep = _ASCII_MAP.get(ch)
        if rep is None:
            rep = ''.join(c for c in unicodedata.normalize('NFKD', ch)
                          if not unicodedata.combining(c))
            if not rep or not rep.isascii():
                rep = '?'
        out.append(rep)
    return ''.join(out), err.end


def console_ascii_fallback():
    """Called once at import: if stdout/stderr is not UTF-8, prints without accents
    instead of stopping with UnicodeEncodeError. A UTF-8 console is left unchanged."""
    try:
        codecs.register_error('ieee_ascii', _ascii_fallback)
    except Exception:
        return
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, 'encoding', None) or '').lower()
        enc = enc.replace('-', '').replace('_', '')
        if enc in ('utf8', 'utf8sig') or not hasattr(stream, 'reconfigure'):
            continue
        try:
            stream.reconfigure(encoding='ascii', errors='ieee_ascii')
        except Exception:
            pass


console_ascii_fallback()
