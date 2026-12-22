"""Tunable parameter dataclass (all sensitivity / size / inpaint parameters)."""
from dataclasses import dataclass
from dataclasses import field
from common.settings import BG_DOWN, SAVE_DARK_PIXELS, SAVE_HIGHLIGHTS, SAVE_INPAINT_AREA, SAVE_MASKS, SAVE_SUMMARY, SAVE_TIMING, TEXT_OVERLAP


def P(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Params:
    work_size: int = P(2048, "working resolution (longest side, px)")

    # background / vignette model
    pre_blur: float = P(2.0, "gaussian sigma before background estimation")
    bg_k: int = P(151, "background closing kernel; larger than the widest defect")
    bg_down: int = P(BG_DOWN, "background closing downscale factor: 2 = fast 2x max-pool bg, 1 = exact 1:1")
    bg_smooth: float = P(20.0, "gaussian sigma of the estimated background")
    norm_ref: float = P(150.0, "reference brightness for normalising darkness")
    norm_floor: float = P(60.0, "min background brightness used in normalisation")

    # usable field
    roi_thr: float = P(30.0, "min background brightness of the usable field")
    edge_margin: int = P(60, "ignore this many px inside the field edge / image border")

    # lens circle (thin rim line)
    ring_margin: int = P(14, "half-width (px) of the exclusion band around the lens circle")
    inside_only: int = P(0, "1 = only keep defects inside the lens circle")
    rim_inner: int = P(30, "lens images: dark rim shading inside the lens circle (px) is cut away from hysteresis")
    ring_min_cov: float = P(0.60, "min circumference fraction for valid lens rim")

    # printed dot-pattern ring
    pattern_area: int = P(250000, "a thin-line-detector blob bigger than this (px^2) is the dot pattern")
    pattern_pad: int = P(8, "extra px excluded around the dot pattern")

    # outputs
    save_masks: bool = P(SAVE_MASKS, "write masks/ folder")
    save_highlights: bool = P(SAVE_HIGHLIGHTS, "write highlights/ folder")
    save_dark_pixels: bool = P(SAVE_DARK_PIXELS, "write dark_pixels/ folder")
    save_inpaint_area: bool = P(SAVE_INPAINT_AREA, "write *_inpaint_area.png")
    save_summary: bool = P(SAVE_SUMMARY, "write summary.csv")
    save_timing: bool = P(SAVE_TIMING, "write timing.csv")

    # smear detection
    smear_blur: float = P(2.0, "gaussian sigma on the darkness map")
    low: float = P(1.0, "weak darkness threshold (hysteresis)")
    high: float = P(12.0, "strong darkness threshold (hysteresis)")
    core_frac: float = P(0.12, "output mask cut fraction")
    detect_floor: float = P(22.0, "tight decision mask floor")
    detect_frac: float = P(0.25, "tight decision mask peak fraction")
    grow_floor: float = P(8.0, "minimum darkness for growth")
    grow_reach: int = P(70, "max px growth from seed")
    rim_regrow: int = P(20, "regrow across rim band (px)")
    close_k: int = P(9, "closing kernel joining parts of one defect (px)")

    # component filter
    min_area: int = P(500, "min region area (px^2)")
    streak_len: int = P(150, "long thin streak min major axis (px)")
    streak_area: int = P(600, "long thin streak min area (px^2)")
    max_area: int = P(60000, "max region area (px^2)")
    min_len: int = P(35, "min major-axis length (px)")
    peak_min: float = P(70.0, "min peak darkness")
    mean_min: float = P(38.0, "min mean darkness")
    particle_mean: float = P(85.0, "solid black particle mean threshold")
    particle_area: int = P(1500, "solid black particle area limit")
    round_max_aspect: float = P(2.0, "round dot max aspect ratio")

    # no-lens profile
    nolens_peak_min: float = P(55.0, "no-lens min peak darkness")
    nolens_mean_min: float = P(22.0, "no-lens min mean darkness")
    nolens_min_area: int = P(1500, "no-lens min area")
    nolens_core_frac: float = P(0.12, "no-lens core cut fraction")

    # faint class
    faint_peak_min: float = P(39.0, "faint class min peak darkness")
    faint_mean_min: float = P(22.0, "faint class min mean darkness")
    faint_min_area: int = P(250, "faint class min area")
    faint_min_len: int = P(25, "faint class min major axis")
    faint_min_width: int = P(11, "faint class min minor axis")
    faint_min_solidity: float = P(0.80, "faint class min solidity")
    faint_max_area: int = P(15000, "faint class max area")
    faint_max_aspect: float = P(12.0, "faint class max aspect ratio")
    faint_round_peak: float = P(55.0, "faint class round blob min peak")

    # engraved numbers / text
    text_overlap: bool = P(TEXT_OVERLAP, "True = keep current behavior; False = exclude smears overlapping text region/lines")
    text_thr: float = P(20.0, "text darkness threshold")
    text_blob_max: int = P(2500, "max small blob area in text zone")
    text_cluster_n: int = P(3, "min glyphs in text cluster")
    text_cluster_dist: int = P(150, "max glyph cluster distance")
    text_nb_radius: int = P(110, "thin-line text neighborhood radius")
    text_nb_n: int = P(3, "min outline fragments in radius")
    text_nb_big: int = P(3, "min letter-sized fragments")
    text_nb_cv: float = P(0.40, "max size CV")
    text_line_max_aspect: float = P(2.8, "max bbox aspect for text lines")
    text_line_max_ell_aspect: float = P(6.0, "max ellipse aspect for text lines")
    text_line_peak_max: float = P(110.0, "max peak darkness for text lines")
    text_protect_k: int = P(13, "thick defect protection kernel")
    text_group_compact: int = P(115, "max extent without loop letter")
    text_line_thr: float = P(12.0, "thin dark outline strength")
    text_leftover_min: int = P(150, "min leftover area after text removal")
    text_peak_max: float = P(85.0, "max glyph peak darkness")
    text_glyph_min: int = P(120, "min glyph area")
    text_glyph_max: int = P(9000, "max glyph area")

    # sharp tears
    tear_ignore: int = P(1, "1 = ignore sharp tears")
    tear_thr: float = P(45.0, "tear thin-line darkness")
    tear_min_len: int = P(60, "single tear line min length")
    tear_piece_len: int = P(15, "crack network min piece length")
    tear_group_len: int = P(150, "crack network min total length")
    tear_group_gap: int = P(30, "crack network max gap")
    tear_max_width: int = P(10, "max tear width")
    tear_reach: int = P(70, "tear exclusion reach")
    tear_overlap: float = P(0.03, "tear exclusion overlap fraction")

    edge_refine: int = P(1, "1 = steep-edge refinement")
    refine_max_frac: float = P(0.28, "max cut fraction for edge refinement")
    rim_hug_dist: int = P(90, "rim shading distance")
    rim_hug_len: int = P(250, "rim shading min arc length")
    rim_hug_peak: float = P(90.0, "rim shading max peak")
    spur_k: int = P(15, "spur trim kernel")
    conf_ref: float = P(150.0, "100% confidence darkness")
    min_solidity: float = P(0.35, "min solidity")
    max_excl_frac: float = P(0.50, "max excluded halo fraction")

    # inpainting
    inpaint_grow: int = P(4, "inpaint mask dilation (px)")
    inpaint_clone: int = P(0, "1 = Poisson texture cloning")
    inpaint_clone_grow: int = P(5, "clone extra growth (px)")
    inpaint_clone_band: int = P(10, "rim band excluded from cloning (px)")
    inpaint_clone_lp: int = P(0, "low-pass blend scale for clone")
    inpaint_halo: int = P(1, "1 = remove faint defect halo")
    inpaint_halo_iters: int = P(2, "halo growth iterations")
    inpaint_halo_k: float = P(2.1, "halo noise sigma threshold")
    inpaint_polar: int = P(1, "1 = polar fill near rim")
    inpaint_polar_in: int = P(140, "polar fill inner limit (px)")
    inpaint_polar_out: int = P(800, "polar fill outer limit (px)")
    inpaint_rim_track: int = P(1, "1 = Viterbi rim tracking")
    inpaint_grain: float = P(1.0, "polar grain transplant strength")
    inpaint_feather: int = P(8, "feather blend width (px)")
    inpaint_method: str = P("smooth", "auto | telea | ns | smooth")
    inpaint_radius: int = P(4, "Telea/NS radius (px)")
    inpaint_blend_dist: float = P(14.0, "Telea-to-smooth blend depth (px)")
    inpaint_rim_band: int = P(8, "rim-line half-width (px)")
    inpaint_rim_zone: int = P(80, "radial rim shading model width (px)")
    inpaint_flatten: int = P(1, "1 = subtract/restore radial rim shading")
    inpaint_noise: int = P(1, "1 = synthetic sensor grain")
    inpaint_noise_gain: float = P(1.0, "grain strength")
    inpaint_margin: int = P(80, "crop context margin (px)")
    inpaint_rim_bridge: int = P(20, "bridge defect mask across rim band (px)")
