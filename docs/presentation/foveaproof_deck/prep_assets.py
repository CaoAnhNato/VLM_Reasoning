"""Prepare cleanly cropped figures, tight transparent LaTeX math PNGs, challenges, and zoomed test cases."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

SRC_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\worktrees\Computer_Vision\r_fovea_cvpr_diagram\docs\figures\foveaproof"
)
XANY_PREVIEW = Path(
    r"C:\Users\Admin\.gemini\antigravity\worktrees\Computer_Vision\r_fovea_cvpr_diagram\data\xanylabeling_workspace\guide_previews\xany_preview_126.jpg"
)
ST_IMAGES_DIR = Path(
    r"C:\Users\Admin\HUIT - Học Tập\Năm 4\Computer_Vision\data\vitextvqa\st_images"
)
PREDICTIONS_PATH = Path(
    r"C:\Users\Admin\.gemini\antigravity\worktrees\Computer_Vision\vlm_research_teamwork_benchmark\results\rel_fovea\predictions.jsonl"
)
BRAIN_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\2373956d-2918-4569-90aa-4d9039ddf0c7"
)
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def trim_white(im: Image.Image, pad: int = 8, thresh: int = 248) -> Image.Image:
    rgb = im.convert("RGB")
    px = rgb.load()
    W, H = rgb.size
    for y in range(H):
        for x in range(W):
            r, g, b = px[x, y]
            if r >= thresh and g >= thresh and b >= thresh:
                px[x, y] = (255, 255, 255)
    inv = ImageOps.invert(rgb)
    bbox = inv.getbbox()
    if bbox:
        l, t, r, b = bbox
        rgb = rgb.crop((max(0, l - pad), max(0, t - pad), min(W, r + pad), min(H, b + pad)))
    return rgb


def clean_generated_art(src_path: Path, dst_name: str, pad: int = 16) -> dict:
    dst = ASSETS_DIR / dst_name
    with Image.open(src_path) as im:
        rgb = trim_white(im, pad=pad, thresh=244)
        rgb.save(dst, format="PNG")
        w, h = rgb.size
    return {"file": dst_name, "w": w, "h": h, "ratio": round(w / h, 4)}


def save_crop(
    src_rel: str,
    dst_name: str,
    box_frac: tuple[float, float, float, float] | None = None,
    box_px: tuple[int, int, int, int] | None = None,
    do_trim: bool = False,
    pad: int = 8,
) -> dict:
    src = SRC_DIR / src_rel
    dst = ASSETS_DIR / dst_name
    with Image.open(src) as im:
        W, H = im.size
        if box_px is not None:
            l, t, r, b = box_px
            cropped = im.crop((max(0, l), max(0, t), min(W, r), min(H, b)))
        elif box_frac is not None:
            lf, tf, rf, bf = box_frac
            l, t, r, b = int(round(W * lf)), int(round(H * tf)), int(round(W * rf)), int(round(H * bf))
            cropped = im.crop((max(0, l), max(0, t), min(W, r), min(H, b)))
        else:
            cropped = im.copy()
        if do_trim:
            cropped = trim_white(cropped, pad=pad, thresh=250)
        else:
            cropped = cropped.convert("RGB")
        cropped.save(dst, format="PNG")
        w, h = cropped.size
    return {"file": dst_name, "w": w, "h": h, "ratio": round(w / h, 4)}


def render_latex_png(tex: str, color_hex: str, dst_name: str, fontsize: int = 34) -> dict:
    """Render tight transparent Computer Modern LaTeX formula PNG with exact ink bounds."""
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(8.0, 1.8), dpi=450)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    ax.text(0.5, 0.5, f"${tex}$", fontsize=fontsize, color=color_hex, ha="center", va="center")
    tmp = ASSETS_DIR / f"_tmp_{dst_name}"
    fig.savefig(tmp, dpi=450, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    with Image.open(tmp) as im:
        rgba = im.convert("RGBA")
        alpha_bbox = rgba.getbbox()
        if alpha_bbox:
            l, t, r, b = alpha_bbox
            W, H = rgba.size
            rgba = rgba.crop((max(0, l - 4), max(0, t - 4), min(W, r + 4), min(H, b + 4)))
        rgba.save(ASSETS_DIR / dst_name, format="PNG")
        w, h = rgba.size
    tmp.unlink(missing_ok=True)
    return {"file": dst_name, "w": w, "h": h, "ratio": round(w / h, 4)}


def make_scene_and_zoom(
    img_name: str,
    scene_box: list[int],
    zoom_box: list[int],
    prefix: str,
    scene_rgb: tuple[int, int, int] = (37, 99, 166),
    gt_inner_box: list[int] | None = None,
    gt_rgb: tuple[int, int, int] = (217, 119, 6),
    zoom_border_rgb: tuple[int, int, int] = (37, 99, 166),
) -> tuple[dict, dict]:
    """Save separate high-res annotated Scene and tight magnified Zoom crop PNGs."""
    src_path = ST_IMAGES_DIR / img_name
    with Image.open(src_path) as raw:
        im = raw.convert("RGB")
    W, H = im.size

    # 1. Full scene with sharp bounding boxes scaled gently to crisp slide resolution
    scale_s = min(1.0, 1000.0 / max(W, H))
    sw, sh = max(1, int(round(W * scale_s))), max(1, int(round(H * scale_s)))
    scene_im = im.resize((sw, sh), Image.Resampling.LANCZOS) if scale_s < 1.0 else im.copy()
    sdraw = ImageDraw.Draw(scene_im)
    sw, sh = scene_im.size

    def sbox(b):
        return [
            max(2, min(sw - 3, int(round(b[0] * (sw / W))))),
            max(2, min(sh - 3, int(round(b[1] * (sh / H))))),
            max(3, min(sw - 2, int(round(b[2] * (sw / W))))),
            max(3, min(sh - 2, int(round(b[3] * (sh / H))))),
        ]

    if gt_inner_box is not None:
        sdraw.rectangle(sbox(gt_inner_box), outline=gt_rgb, width=max(3, int(sw * 0.005)))
    sdraw.rectangle(sbox(scene_box), outline=scene_rgb, width=max(4, int(sw * 0.006)))

    scene_file = f"{prefix}_scene.png"
    scene_im.save(ASSETS_DIR / scene_file, format="PNG")
    scene_meta = {"file": scene_file, "w": sw, "h": sh, "ratio": round(sw / sh, 4)}

    # 2. Tight magnified Zoom crop upscaled cleanly for razor-sharp edge display
    zx1, zy1, zx2, zy2 = [int(round(v)) for v in zoom_box]
    zx1 = max(0, min(W - 2, zx1))
    zy1 = max(0, min(H - 2, zy1))
    zx2 = max(zx1 + 2, min(W, zx2))
    zy2 = max(zy1 + 2, min(H, zy2))
    crop_im = im.crop((zx1, zy1, zx2, zy2))
    cw, ch = crop_im.size
    if cw < 640:
        up = max(1.0, min(4.0, 720.0 / cw))
        crop_im = crop_im.resize((int(round(cw * up)), int(round(ch * up))), Image.Resampling.LANCZOS)
    zw, zh = crop_im.size
    zdraw = ImageDraw.Draw(crop_im)
    bw = max(3, int(round(min(zw, zh) * 0.015)))
    zdraw.rectangle([0, 0, zw - 1, zh - 1], outline=zoom_border_rgb, width=bw)

    zoom_file = f"{prefix}_zoom.png"
    crop_im.save(ASSETS_DIR / zoom_file, format="PNG")
    zoom_meta = {"file": zoom_file, "w": zw, "h": zh, "ratio": round(zw / zh, 4)}
    return scene_meta, zoom_meta


def pad_tight(box: list[int], W: int, H: int, px_frac: float = 0.22, py_frac: float = 0.55, min_w: int = 120, min_h: int = 44) -> list[int]:
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px = max(int(bw * px_frac), max(0, (min_w - bw) // 2))
    py = max(int(bh * py_frac), max(0, (min_h - bh) // 2))
    return [max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)]


def main() -> None:
    manifest: dict[str, dict] = {}

    # 1. Main Architecture & Stage diagrams trimmed tight
    manifest["fig2_full"] = save_crop("fig2_foveaproof_architecture.png", "fig2_full.png", do_trim=True, pad=6)

    s1_src = SRC_DIR / "fig2_foveaproof_architecture.png"
    with Image.open(s1_src) as im:
        W, H = im.size
        cropped = im.crop((int(W * 0.005), int(H * 0.02), int(W * 0.382), int(H * 0.71))).copy()
        cw, ch = cropped.size
        ImageDraw.Draw(cropped).rectangle((int(cw * 0.82), 420, cw, ch), fill=(255, 255, 255))
        cropped = trim_white(cropped, pad=6, thresh=250)
        cropped.save(ASSETS_DIR / "fig2_stage1_crop.png", format="PNG")
        cw, ch = cropped.size
        manifest["fig2_stage1_crop"] = {"file": "fig2_stage1_crop.png", "w": cw, "h": ch, "ratio": round(cw / ch, 4)}

    manifest["fig3_kv_cache"] = save_crop("fig3_kv_cache_counterfactual_scoring.png", "fig3_kv_cache.png", do_trim=True, pad=6)

    # 2. Demo screenshots
    manifest["demo_01_full"] = save_crop("demo_screenshots/01_interactive_demo_top.png", "demo_01_full.png", box_px=(0, 48, 1440, 756))
    manifest["demo_02_stage2"] = save_crop("demo_screenshots/02_interactive_demo_stage2_debias.png", "demo_02_stage2.png", box_px=(384, 376, 1336, 880))
    manifest["demo_03_stage3"] = save_crop("demo_screenshots/03_interactive_demo_stage3_keep_zoom.png", "demo_03_stage3.png", box_px=(336, 114, 1408, 886))
    manifest["demo_06_livegpu"] = save_crop("demo_screenshots/06_live_gpu_inference_result.png", "demo_06_livegpu.png", box_px=(336, 112, 1408, 898))

    # 3. X-AnyLabeling dataset preview
    with Image.open(XANY_PREVIEW) as im:
        rgb = im.convert("RGB")
        rgb.save(ASSETS_DIR / "dataset_xany_126.png", format="PNG")
        w, h = rgb.size
    manifest["dataset_xany_126"] = {"file": "dataset_xany_126.png", "w": w, "h": h, "ratio": round(w / h, 4)}

    # 4. Crisp Transparent LaTeX Formulas (Unified #0F172A Ink across whole deck!)
    ink = "#0F172A"
    # Slide 5: 6 Metrics
    manifest["tex_m1_f1"] = render_latex_png(r"\mathrm{F}_1 = \frac{2PR}{P + R}", ink, "tex_m1_f1.png", fontsize=30)
    manifest["tex_m2_em"] = render_latex_png(r"\mathrm{EM} = \mathbf{1}[\,\hat{y} = y\,]", ink, "tex_m2_em.png", fontsize=30)
    manifest["tex_m3_anls"] = render_latex_png(r"\mathrm{ANLS}_{\tau=0.5} = 1 - \frac{d(\hat{y}, y)}{\max(|\hat{y}|, |y|)}", ink, "tex_m3_anls.png", fontsize=28)
    manifest["tex_m4_sub"] = render_latex_png(r"\mathrm{Sub} = \mathbf{1}[\,y \subseteq \hat{y}\,]", ink, "tex_m4_sub.png", fontsize=30)
    manifest["tex_m5_comp"] = render_latex_png(r"\mathrm{Comp} = 0.5\,(\mathrm{F}_1 + \mathrm{Sub})", ink, "tex_m5_comp.png", fontsize=28)
    manifest["tex_m6_vqa"] = render_latex_png(r"\mathrm{Acc}_{\mathrm{VQA}} = \min\!\left(1,\, \frac{n_{\mathrm{match}}}{3}\right)", ink, "tex_m6_vqa.png", fontsize=28)

    # Slide 6: 4 Enlarged Hyperparameters
    manifest["tex_tau_sal"] = render_latex_png(r"\tau_{\mathrm{sal}} = 0.25", ink, "tex_tau_sal.png", fontsize=36)
    manifest["tex_p_ctx"] = render_latex_png(r"p_{\mathrm{ctx}} = 0.60", ink, "tex_p_ctx.png", fontsize=36)
    manifest["tex_lambda_cf"] = render_latex_png(r"\lambda_{\mathrm{cf}} = 0.35", ink, "tex_lambda_cf.png", fontsize=36)
    manifest["tex_tau_len"] = render_latex_png(r"\tau_{\mathrm{len}} = 0.15", ink, "tex_tau_len.png", fontsize=36)

    # Slide 9 (Stage 1)
    manifest["tex_s1_rel"] = render_latex_png(r"R = \frac{\mathbf{A}_q}{\mathbf{A}_{\mathrm{gen}} + 10^{-6}},\;\; w_{\ell,h} = \max(0,\, \log N_v - H)", ink, "tex_s1_rel.png", fontsize=28)
    manifest["tex_s1_pad"] = render_latex_png(r"\hat{S} \geq \tau_{\mathrm{sal}},\;\; \tilde{R}_1 = \mathrm{Pad}(R_1,\, p_{\mathrm{ctx}})", ink, "tex_s1_pad.png", fontsize=28)

    # Slide 10 (Stage 2)
    manifest["tex_s2_views"] = render_latex_png(r"\mathcal{V} = \{V_0,\, V_{\mathrm{crop}},\, [V_0 + V_{\mathrm{crop}}]\}", ink, "tex_s2_views.png", fontsize=28)
    manifest["tex_s2_vcd"] = render_latex_png(r"\mathbf{z}_{\mathrm{cd}} = \mathbf{z}_{+} + \alpha_t(\mathbf{z}_{+} - \mathbf{z}_{\varnothing})", ink, "tex_s2_vcd.png", fontsize=28)

    # Slide 11 (Stage 3)
    manifest["tex_s3_gate"] = render_latex_png(r"\Delta_{\mathrm{cf}} = \ell(h_0 \mid V_0) - \ell(h_0 \mid V_{\mathrm{cf}}) > 0", ink, "tex_s3_gate.png", fontsize=28)
    manifest["tex_s3_mbr"] = render_latex_png(r"E_j = \frac{S_j}{L_j^{\tau_{\mathrm{len}}}} + \log w_j + \lambda_{\mathrm{cf}}\, g\,\tanh(\Delta_{\mathrm{cf}})", ink, "tex_s3_mbr.png", fontsize=26)

    # 5. Artwork
    manifest["cover_fovea_hero"] = clean_generated_art(BRAIN_DIR / "cover_fovea_hero_1796888445190.jpg", "cover_fovea_hero.png", pad=16)
    manifest["conclusion_lens_check"] = clean_generated_art(BRAIN_DIR / "conclusion_lens_check_v2_1796888463506.jpg", "conclusion_lens_check.png", pad=16)

    # 6. Challenge pairs (Unified Royal Blue ROI/Zoom framing across all 4 challenges)
    ch_specs = [
        ("ch1", "77.jpg", [432, 476, 631, 500], pad_tight([432, 476, 631, 500], 1280, 960, 0.16, 0.75, 220, 66)),
        ("ch2", "296.jpg", [331, 346, 407, 367], pad_tight([331, 346, 407, 367], 900, 600, 0.45, 1.10, 175, 66)),
        ("ch3", "811.jpg", [1258, 193, 1371, 214], pad_tight([1258, 193, 1371, 214], 1600, 1200, 0.45, 1.25, 220, 74)),
        ("ch4", "2709.jpg", [461, 359, 619, 411], pad_tight([461, 359, 619, 411], 620, 414, 0.10, 0.30, 170, 64)),
    ]
    for prefix, img_name, gbox, zbox in ch_specs:
        sm, zm = make_scene_and_zoom(
            img_name, gbox, zbox, prefix,
            scene_rgb=(220, 38, 38), zoom_border_rgb=(220, 38, 38)
        )
        manifest[f"{prefix}_scene"] = sm
        manifest[f"{prefix}_zoom"] = zm

    # 7. 10 Qualitative Win Cases with TIGHT ultra-readable zoom crops
    fp = {
        r["sample_key"]: r
        for line in PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for r in [json.loads(line)]
    }
    case_configs = [
        # (prefix, sample_key, px_frac, py_frac, min_w, min_h)
        ("case01", "7909_2709.jpg", 0.12, 0.30, 170, 64),    # Báo Đà Nẵng
        ("case02", "10835_3628.jpg", 0.18, 0.90, 195, 58),   # Bánh đa cá rô đồng
        ("case03", "7623_2617.jpg", 0.18, 0.85, 150, 56),    # Ấm áp như lòng mẹ
        ("case04", "2313_874.jpg", 0.14, 0.40, 175, 36),     # 59, KP.7, Thống Nhất (no sliced upper text)
        ("case05", "10770_3605.jpg", 0.35, 0.85, 136, 56),   # 60C-181.36
        ("case06", "4822_1695.jpg", 0.18, 0.45, 300, 110),   # Hotline: 1800 6928
        ("case07", "4729_1671.jpg", 0.55, 0.25, 100, 74),    # 49-H1 066.57
        ("case08", "3651_1321.jpg", 0.12, 0.70, 195, 48),    # inanthuanphong@gmail.com
        ("case09", "3314_1212.jpg", 0.14, 0.12, 175, 145),   # Tôi không muốn cô đơn
        ("case10", "8363_2841.jpg", 0.16, 0.18, 195, 42),    # Chiều rộng khống chế : 8m (no sliced upper line)
    ]
    for prefix, sample_key, px_f, py_f, mw, mh in case_configs:
        r = fp[sample_key]
        img_name = r["image_name"]
        with Image.open(ST_IMAGES_DIR / img_name) as im:
            W, H = im.size
        pbox = r["pred_bbox"]
        gbox = r["gt_bbox"]
        if sample_key == "8363_2841.jpg":
            zbox = [max(0, gbox[0] - 25), max(0, gbox[1] - 3), min(W, gbox[2] + 35), min(H, gbox[3] + 18)]
        else:
            zbox = pad_tight(gbox, W, H, px_frac=px_f, py_frac=py_f, min_w=mw, min_h=mh)
        sm, zm = make_scene_and_zoom(
            img_name, pbox, zbox, prefix,
            scene_rgb=(21, 128, 61),       # Emerald Focus ROI in full scene
            gt_inner_box=gbox,
            gt_rgb=(217, 119, 6),          # Amber hairline pinpointing GT text
            zoom_border_rgb=(21, 128, 61), # Emerald matching border on tight crop
        )
        manifest[f"{prefix}_scene"] = sm
        manifest[f"{prefix}_zoom"] = zm

    manifest_path = ASSETS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} assets to {manifest_path}")


if __name__ == "__main__":
    main()
