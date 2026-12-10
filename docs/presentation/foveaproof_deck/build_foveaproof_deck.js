const fs = require("fs");
const path = require("path");
const PptxGenJS = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FiAward, FiArrowRight } = require("react-icons/fi");
const { applyTheme } = require(
  "C:/Users/Admin/.gemini/config/plugins/pptx-studio/skills/pptx-studio/scripts/apply_theme.js"
);

const DECK_DIR = __dirname;
const ASSETS_DIR = path.join(DECK_DIR, "assets");
const IS_GSLIDES = process.argv.includes("--gslides");
const OUT_PPTX = IS_GSLIDES
  ? path.join(DECK_DIR, "FoveaProof_ViTextVQA_GSlides.pptx")
  : path.resolve(DECK_DIR, "..", "FoveaProof_ViTextVQA_Presentation.pptx");
const MANIFEST = JSON.parse(
  fs.readFileSync(path.join(ASSETS_DIR, "manifest.json"), "utf8")
);

// Restrained Pure-White Scientific Editorial System (85% #FFFFFF, 10% Ink/Hairlines, 5% Royal Blue Accent)
const THEME = {
  name: "FoveaProof Scientific White Montserrat",
  headFontFace: "Montserrat",
  bodyFontFace: "Montserrat",
  colors: {
    dk1: "0F172A", // Deep ink (primary titles, headings, body ink)
    lt1: "FFFFFF", // Pure white slide canvas
    dk2: "475569", // Muted slate (eyebrows, footers, captions)
    lt2: "F8FAFC", // Uniform subtle neutral fill (never alternated by hue)
    accent1: "1D4ED8", // Primary structural royal blue accent (sparingly)
    accent2: "2563A6", // DeepMind-style academic royal blue
    accent3: "B91C1C", // Semantic error-only crimson (V0 wrong strings on test cases)
    accent4: "15803D", // Semantic win-only emerald (FP right strings & Δ badges on test cases)
    accent5: "DCEEFF", // Highlight sky-blue row fill (DeepMind benchmark focal row)
    accent6: "F1F5F9", // Light slate header / neutral callout
    hlink: "2563A6",
    folHlink: "475569",
  },
};

const HX = {
  white: "FFFFFF",
  ink: "0F172A",
  body: "334155",
  muted: "475569",
  subtleText: "64748B",
  panelBg: "F8FAFC",
  border: "CBD5E1",
  borderLight: "E2E8F0",
  ruleDark: "334155",
  royalBlue: "2563A6",
  winFill: "DCEEFF",
  winAlt: "EFF6FF",
  badgeWinBg: "ECFDF5",
  badgeWinBorder: "86EFAC",
  semanticGreen: "15803D",
  semanticRed: "B91C1C",
  chartBlue: "2563A6",
  chartSlate: "94A3B8",
};

function fitBox(assetKey, box) {
  const info = MANIFEST[assetKey];
  if (!info) throw new Error(`Missing asset in manifest.json: ${assetKey}`);
  const targetRatio = box.w / box.h;
  let w, h, x, y;
  if (info.ratio >= targetRatio) {
    w = box.w;
    h = box.w / info.ratio;
    x = box.x;
    y = box.y + (box.h - h) / 2;
  } else {
    h = box.h;
    w = box.h * info.ratio;
    x = box.x + (box.w - w) / 2;
    y = box.y;
  }
  return {
    path: path.join(ASSETS_DIR, info.file),
    x: Number(x.toFixed(3)),
    y: Number(y.toFixed(3)),
    w: Number(w.toFixed(3)),
    h: Number(h.toFixed(3)),
  };
}

function escXml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function renderBarChartPng() {
  const W = 1800, H = 1140;
  const rows = [
    { name: "FoveaProof (1B)", f1: 73.5, em: 51.64, highlight: true },
    { name: "Vintern-1B V0", f1: 70.19, em: 47.46 },
    { name: "Zoom-Contrast (1B)", f1: 64.12, em: 36.99 },
    { name: "AvisC (1B)", f1: 56.02, em: 24.22 },
    { name: "Qwen2.5-VL-3B", f1: 53.17, em: 23.65 },
    { name: "EraX-VL-7B", f1: 51.69, em: 18.25 },
    { name: "Vintern-1B (Gốc)", f1: 48.3, em: 15.22 },
    { name: "Aya-Vision-8B", f1: 22.59, em: 4.09 },
  ];
  const x0 = 480, xMax = 1660, axisMax = 88;
  const yStart = 122, rowStep = 112, yBot = 1022;
  const px = (v) => x0 + (v / axisMax) * (xMax - x0);

  let body = `<rect width="${W}" height="${H}" fill="#FFFFFF"/>`;
  body += `<rect x="640" y="34" width="26" height="26" rx="4" fill="#2563A6"/>`;
  body += `<text x="678" y="57" font-family="Montserrat, Arial, sans-serif" font-size="28" fill="#0F172A">Token F1 (%)</text>`;
  body += `<rect x="970" y="34" width="26" height="26" rx="4" fill="#94A3B8"/>`;
  body += `<text x="1008" y="57" font-family="Montserrat, Arial, sans-serif" font-size="28" fill="#0F172A">Exact Match (%)</text>`;

  for (const tick of [0, 20, 40, 60, 80]) {
    const gx = px(tick).toFixed(1);
    const stroke = tick === 0 ? "#64748B" : "#E2E8F0";
    const sw = tick === 0 ? 2.5 : 1.5;
    body += `<line x1="${gx}" y1="100" x2="${gx}" y2="${yBot}" stroke="${stroke}" stroke-width="${sw}"/>`;
    body += `<text x="${gx}" y="${yBot + 46}" text-anchor="middle" font-family="Montserrat, Arial, sans-serif" font-size="26" fill="#475569">${tick}</text>`;
  }
  body += `<line x1="${x0}" y1="${yBot}" x2="${xMax}" y2="${yBot}" stroke="#64748B" stroke-width="2.5"/>`;

  rows.forEach((r, i) => {
    const ry = yStart + i * rowStep;
    const fw = Math.max(4, px(r.f1) - x0);
    const ew = Math.max(4, px(r.em) - x0);
    const labelColor = r.highlight ? "#2563A6" : "#0F172A";
    const labelWeight = r.highlight ? "700" : "500";
    body += `<text x="${x0 - 22}" y="${ry + 49}" text-anchor="end" font-family="Montserrat, Arial, sans-serif" font-size="30" font-weight="${labelWeight}" fill="${labelColor}">${escXml(r.name)}</text>`;
    body += `<rect x="${x0}" y="${ry + 6}" width="${fw.toFixed(1)}" height="32" rx="3" fill="#2563A6"/>`;
    body += `<text x="${(x0 + fw + 14).toFixed(1)}" y="${ry + 31}" font-family="Montserrat, Arial, sans-serif" font-size="26" font-weight="${labelWeight}" fill="#0F172A">${r.f1.toFixed(1)}</text>`;
    body += `<rect x="${x0}" y="${ry + 44}" width="${ew.toFixed(1)}" height="32" rx="3" fill="#94A3B8"/>`;
    body += `<text x="${(x0 + ew + 14).toFixed(1)}" y="${ry + 69}" font-family="Montserrat, Arial, sans-serif" font-size="26" fill="#475569">${r.em.toFixed(1)}</text>`;
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${body}</svg>`;
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return `image/png;base64,${buf.toString("base64")}`;
}

async function iconPng(IconComp, colorHexNoHash, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(IconComp, { color: `#${colorHexNoHash}`, size })
  );
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return `image/png;base64,${buf.toString("base64")}`;
}

// Quiet borderless uppercase section eyebrow (zero pill capsule slop)
function addSectionEyebrow(slide, text, x = 0.55, y = 0.16) {
  slide.addText(text, {
    x,
    y,
    w: 7.2,
    h: 0.22,
    fontFace: THEME.headFontFace,
    fontSize: 10,
    bold: true,
    color: HX.subtleText,
    align: "left",
    valign: "middle",
    charSpacing: 1.0,
    margin: 0,
    isTextBox: true,
  });
}

function addSlideTitle(slide, C, text, fontSize = 36) {
  slide.addText(text, {
    placeholder: "title",
    fontFace: THEME.headFontFace,
    fontSize,
    bold: true,
    align: "left",
    color: C.text1,
  });
}

// Crisp flat architectural panel (zero tinted rainbow fills or heavy drop shadows)
function addPanel(slide, { x, y, w, h, fill = HX.white, border = HX.border, lineWidth = 0.75, radius = 0.05 }) {
  slide.addShape("roundRect", {
    x,
    y,
    w,
    h,
    rectRadius: radius,
    fill: { color: fill },
    line: { color: border, width: lineWidth },
  });
}

async function main() {
  const pres = new PptxGenJS();
  pres.layout = "LAYOUT_16x9"; // 10" x 5.625"
  pres.title = "FoveaProof: Nâng cao Độ chính xác Đọc chữ Tiếng Việt trên ViTextVQA";
  pres.author = "Nhóm nghiên cứu FoveaProof — GVHD: TS. Phùng Thế Bảo";
  pres.theme = {
    headFontFace: THEME.headFontFace,
    bodyFontFace: THEME.bodyFontFace,
  };
  const C = pres.SchemeColor;

  const icons = {
    awardBlue: await iconPng(FiAward, HX.royalBlue),
    arrowGray: await iconPng(FiArrowRight, HX.subtleText),
  };

  pres.defineSlideMaster({
    title: "COVER_WHITE",
    background: { color: C.background1 },
  });

  pres.defineSlideMaster({
    title: "CONTENT_WHITE",
    background: { color: C.background1 },
    objects: [
      {
        placeholder: {
          options: {
            name: "title",
            type: "title",
            x: 0.55,
            y: 0.38,
            w: 9.00,
            h: 0.54,
            fontFace: THEME.headFontFace,
            fontSize: 36,
            bold: true,
            align: "left",
            color: C.text1,
            margin: 0,
          },
          text: "",
        },
      },
      {
        text: {
          text: "FoveaProof  |  ViTextVQA",
          options: {
            x: 0.55,
            y: 5.31,
            w: 5.5,
            h: 0.22,
            fontFace: THEME.bodyFontFace,
            fontSize: 10,
            color: C.text2,
            margin: 0,
          },
        },
      },
    ],
    slideNumber: {
      x: 8.75,
      y: 5.31,
      w: 0.70,
      h: 0.22,
      fontFace: THEME.bodyFontFace,
      fontSize: 10,
      color: C.text2,
      align: "right",
    },
  });

  // =========================================================================
  // SECTION 1: ĐẶT VẤN ĐỀ & DỮ LIỆU (Slides 1 - 5)
  // =========================================================================
  pres.addSection({ title: "Đặt vấn đề & Dữ liệu" });

  // SLIDE 1: TRANG BÌA (Clean Academic White Cover)
  {
    const slide = pres.addSlide({ masterName: "COVER_WHITE", sectionTitle: "Đặt vấn đề & Dữ liệu" });

    slide.addText(
      "Nâng cao Độ chính xác\nĐọc chữ Tiếng Việt\nbằng FoveaProof",
      {
        x: 0.55,
        y: 0.62,
        w: 6.15,
        h: 1.96,
        fontFace: THEME.headFontFace,
        fontSize: 36,
        bold: true,
        color: C.text1,
        valign: "top",
        lineSpacingMultiple: 1.08,
        margin: 0,
        isTextBox: true,
      }
    );

    addPanel(slide, {
      x: 0.55,
      y: 2.86,
      w: 5.95,
      h: 0.48,
      fill: HX.panelBg,
      border: HX.border,
    });
    slide.addImage({
      data: icons.awardBlue,
      x: 0.74,
      y: 2.97,
      w: 0.25,
      h: 0.25,
    });
    slide.addText(
      [
        { text: "GVHD: ", options: { bold: false, color: C.text2 } },
        { text: "TS. Phùng Thế Bảo", options: { bold: true, color: HX.royalBlue } },
      ],
      {
        x: 1.10,
        y: 2.88,
        w: 5.20,
        h: 0.44,
        fontFace: THEME.headFontFace,
        fontSize: 15,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      }
    );

    const rows = [
      [
        { text: "1. Đoàn Trần Cao Anh (Nhóm trưởng)", options: { bold: true, color: C.text1, align: "left" } },
        { text: "2045230005", options: { bold: true, color: HX.royalBlue, align: "right" } },
      ],
      [
        { text: "2. Trần Cẩm Tú", options: { color: C.text1, align: "left" } },
        { text: "2045230087", options: { bold: true, color: HX.royalBlue, align: "right" } },
      ],
      [
        { text: "3. Trương Phú Triệu", options: { color: C.text1, align: "left" } },
        { text: "2045230112", options: { bold: true, color: HX.royalBlue, align: "right" } },
      ],
      [
        { text: "4. Phan Thanh Tâm", options: { color: C.text1, align: "left" } },
        { text: "2045230082", options: { bold: true, color: HX.royalBlue, align: "right" } },
      ],
    ];
    slide.addTable(rows, {
      x: 0.55,
      y: 3.48,
      w: 5.95,
      colW: [4.25, 1.70],
      rowH: [0.40, 0.40, 0.40, 0.40],
      fontFace: THEME.bodyFontFace,
      fontSize: 14,
      fill: { color: HX.white },
      border: { type: "solid", color: HX.borderLight, pt: 0.75 },
      valign: "middle",
      margin: [0.04, 0.12, 0.04, 0.12],
    });

    slide.addImage(
      fitBox("cover_fovea_hero", { x: 6.72, y: 0.54, w: 2.80, h: 4.62 })
    );
    slide.addNotes(
      "Slide bìa giới thiệu đề tài FoveaProof trên bài toán ViTextVQA, GVHD TS. Phùng Thế Bảo và 4 thành viên nhóm."
    );
  }

  // SLIDE 2: THÁCH THỨC DỮ LIỆU (1/2) — Restrained Neutral Editorial (Zero Rainbow Text/Pastel Fill)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Đặt vấn đề & Dữ liệu" });
    addSectionEyebrow(slide, "THÁCH THỨC DỮ LIỆU · PHẦN 1/2");
    addSlideTitle(slide, C, "Thách thức Dữ liệu (1/2)");

    const challenges = [
      {
        x: 0.55,
        title: "01. Chữ siêu nhỏ (<1% ảnh)",
        desc: "Chữ chỉ cao 8–18 px ở mức nén 448px làm nhòe nét chữ và dấu thanh.",
        sceneKey: "ch1_scene",
        zoomKey: "ch1_zoom",
        ansText: "Đáp án: 24 đường 52, P. An Phú, Q2",
        metaText: "Mẫu 77.jpg  ·  Diện tích 0.60%  ·  11.2 px",
      },
      {
        x: 5.15,
        title: "02. Trải dài & phân mảnh",
        desc: "Ảnh ghép đa khung hoặc dải băng rôn dễ bị cắt đứt đoạn.",
        sceneKey: "ch2_scene",
        zoomKey: "ch2_zoom",
        ansText: "Đáp án: Giảm giá 20%",
        metaText: "Mẫu 296.jpg  ·  Diện tích 0.42%  ·  13.4 px",
      },
    ];

    for (const ch of challenges) {
      addPanel(slide, { x: ch.x, y: 1.12, w: 4.30, h: 4.02, fill: HX.white, border: HX.border });
      slide.addText(ch.title, {
        x: ch.x + 0.20,
        y: 1.24,
        w: 3.90,
        h: 0.34,
        fontFace: THEME.headFontFace,
        fontSize: 17.5,
        bold: true,
        color: HX.ink,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(ch.desc, {
        x: ch.x + 0.20,
        y: 1.62,
        w: 3.90,
        h: 0.56,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.15,
        margin: 0,
        isTextBox: true,
      });

      // Clean un-carded image pair directly on #FFFFFF canvas
      slide.addImage(fitBox(ch.sceneKey, { x: ch.x + 0.20, y: 2.26, w: 1.94, h: 1.66 }));
      slide.addImage(fitBox(ch.zoomKey, { x: ch.x + 2.22, y: 2.26, w: 1.88, h: 1.66 }));

      slide.addText(ch.ansText, {
        x: ch.x + 0.20,
        y: 4.08,
        w: 3.90,
        h: 0.30,
        fontFace: THEME.headFontFace,
        fontSize: 14,
        bold: true,
        color: HX.ink,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
      addPanel(slide, {
        x: ch.x + 0.20,
        y: 4.46,
        w: 3.90,
        h: 0.34,
        fill: HX.panelBg,
        border: HX.borderLight,
      });
      slide.addText(ch.metaText, {
        x: ch.x + 0.28,
        y: 4.46,
        w: 3.74,
        h: 0.34,
        fontFace: THEME.bodyFontFace,
        fontSize: 12,
        color: HX.muted,
        align: "center",
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
    }
    slide.addNotes(
      "Hai thách thức đầu tiên trên dữ liệu ViTextVQA với bố cục trắng tối giản, tiết chế màu chữ để người nghe tập trung vào ảnh và vùng chữ chuẩn."
    );
  }

  // SLIDE 3: THÁCH THỨC DỮ LIỆU (2/2) — Restrained Neutral Editorial
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Đặt vấn đề & Dữ liệu" });
    addSectionEyebrow(slide, "THÁCH THỨC DỮ LIỆU · PHẦN 2/2");
    addSlideTitle(slide, C, "Thách thức Dữ liệu (2/2)");

    const rows = [
      {
        y: 1.14,
        title: "03. Biển hiệu cạnh tranh",
        desc: "Siêu thị, phố đông có nhiều bảng giá sát nhau làm VLM đọc nhầm biển kế bên.",
        caption: "Mẫu 811.jpg · \"đùi ếch tươi\" (0.39% ảnh · 8.4 px)",
        sceneKey: "ch3_scene",
        zoomKey: "ch3_zoom",
      },
      {
        y: 3.22,
        title: "04. Ánh sáng tối & thiên kiến",
        desc: "Chữ chìm mờ khiến VLM đoán mò cụm từ quen miệng thay vì đọc chữ thật.",
        caption: "Mẫu 2709.jpg · Nhầm \"Báo Đàn Ông\" thay vì \"Báo Đà Nẵng\"",
        sceneKey: "ch4_scene",
        zoomKey: "ch4_zoom",
      },
    ];

    for (const rw of rows) {
      addPanel(slide, { x: 0.55, y: rw.y, w: 8.90, h: 1.90, fill: HX.white, border: HX.border });
      slide.addText(rw.title, {
        x: 0.78,
        y: rw.y + 0.16,
        w: 4.10,
        h: 0.34,
        fontFace: THEME.headFontFace,
        fontSize: 17.5,
        bold: true,
        color: HX.ink,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(rw.desc, {
        x: 0.78,
        y: rw.y + 0.58,
        w: 4.10,
        h: 0.70,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.15,
        margin: 0,
        isTextBox: true,
      });
      slide.addText(rw.caption, {
        x: 0.78,
        y: rw.y + 1.38,
        w: 4.10,
        h: 0.34,
        fontFace: THEME.bodyFontFace,
        fontSize: 12,
        bold: true,
        color: HX.muted,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });

      slide.addImage(fitBox(rw.sceneKey, { x: 5.02, y: rw.y + 0.12, w: 2.18, h: 1.66 }));
      slide.addImage(fitBox(rw.zoomKey, { x: 7.28, y: rw.y + 0.12, w: 2.02, h: 1.66 }));
    }
    slide.addNotes(
      "Hai thách thức tiếp theo: nhiều bảng giá cạnh tranh và thiên kiến ngôn ngữ trong điều kiện ánh sáng tối."
    );
  }

  // SLIDE 4: BỘ DỮ LIỆU & KIỂM THỬ NHÓM (Unified KPI Surface — Zero Rainbow Alternation)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Đặt vấn đề & Dữ liệu" });
    addSectionEyebrow(slide, "DỮ LIỆU & KIỂM THỬ");
    addSlideTitle(slide, C, "Bộ Dữ liệu & Kiểm thử Nhóm");

    const kpis = [
      { x: 0.55, big: "16,762 ảnh", sub: "50,342 câu hỏi toàn bộ tập ViTextVQA" },
      { x: 3.57, big: "400 ảnh · 1,222 câu", sub: "Rút từ dev, kèm 1,037 vùng Swin" },
      { x: 6.59, big: "4 thành viên", sub: "Kiểm chứng 100 ảnh/người bằng tay" },
    ];
    for (const k of kpis) {
      addPanel(slide, { x: k.x, y: 1.12, w: 2.86, h: 1.06, fill: HX.panelBg, border: HX.border });
      slide.addText(k.big, {
        x: k.x + 0.18,
        y: 1.22,
        w: 2.50,
        h: 0.34,
        fontFace: THEME.headFontFace,
        fontSize: 18,
        bold: true,
        color: HX.royalBlue,
        valign: "top",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(k.sub, {
        x: k.x + 0.18,
        y: 1.62,
        w: 2.50,
        h: 0.48,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.12,
        margin: 0,
        isTextBox: true,
      });
    }

    addPanel(slide, { x: 0.55, y: 2.36, w: 4.55, h: 2.74, fill: HX.white, border: HX.border });
    slide.addText("Quy trình Kiểm chứng", {
      x: 0.77,
      y: 2.50,
      w: 4.10,
      h: 0.32,
      fontFace: THEME.headFontFace,
      fontSize: 17,
      bold: true,
      color: HX.ink,
      valign: "top",
      margin: 0,
      isTextBox: true,
    });
    slide.addText(
      [
        {
          text: "Chia đều 400 ảnh cho 4 thành viên (1–100, 101–200, 201–300, 301–400).",
          options: { bullet: { indent: 12 }, paraSpaceAfter: 6, breakLine: true },
        },
        {
          text: "Khoanh vùng Q{k}_gt trên X-AnyLabeling, bổ sung biến thể đáp án.",
          options: { bullet: { indent: 12 }, paraSpaceAfter: 6, breakLine: true },
        },
        {
          text: "Tách TUNE_60 (60), HOLDOUT_140 (140) và UNSEEN_340 (1,026 câu).",
          options: { bullet: { indent: 12 }, paraSpaceAfter: 0 },
        },
      ],
      {
        x: 0.77,
        y: 2.92,
        w: 4.10,
        h: 2.08,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.15,
        margin: 0,
        isTextBox: true,
      }
    );

    addPanel(slide, { x: 5.30, y: 2.36, w: 4.15, h: 2.36, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("dataset_xany_126", { x: 5.36, y: 2.42, w: 4.03, h: 2.24 }));
    slide.addText("Minh họa khoanh vùng Q{k}_gt trên X-AnyLabeling (Ảnh 126.jpg)", {
      x: 5.30,
      y: 4.78,
      w: 4.15,
      h: 0.36,
      fontFace: THEME.bodyFontFace,
      fontSize: 11.5,
      italic: true,
      color: HX.muted,
      align: "center",
      valign: "top",
      margin: 0,
      isTextBox: true,
    });
    slide.addNotes(
      "Tổng quan bộ ViTextVQA và quy trình 4 thành viên rà soát thủ công 400 ảnh / 1,222 câu hỏi trên X-AnyLabeling."
    );
  }

  // SLIDE 5: SÁU THƯỚC ĐO ĐÁNH GIÁ CHUẨN (Uniform Panels + 100% LaTeX Formulas)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Đặt vấn đề & Dữ liệu" });
    addSectionEyebrow(slide, "GIAO THỨC ĐÁNH GIÁ STRICT A*");
    addSlideTitle(slide, C, "Sáu Thước đo Đánh giá Chuẩn");

    const metrics = [
      { num: "01", name: "Token F1", tex: "tex_m1_f1", desc: "Trung bình điều hòa đa tập từ chuẩn SQuAD." },
      { num: "02", name: "Exact Match", tex: "tex_m2_em", desc: "Khớp 100% toàn chuỗi sau chuẩn hóa NFC." },
      { num: "03", name: "ANLS", tex: "tex_m3_anls", desc: "Tương đồng Levenshtein ICDAR theo độ dài." },
      { num: "04", name: "Substring", tex: "tex_m4_sub", desc: "Chứa trọn đáp án chuẩn liên tiếp (chỉ số độc lập)." },
      { num: "05", name: "Composite", tex: "tex_m5_comp", desc: "Trung bình cân bằng giữa hai thước đo từ." },
      { num: "06", name: "VQA Accuracy", tex: "tex_m6_vqa", desc: "Đồng thuận trên bộ biến thể đáp án chuẩn." },
    ];

    metrics.forEach((m, idx) => {
      const col = idx % 3;
      const row = Math.floor(idx / 3);
      const x = 0.55 + col * 3.03;
      const y = 1.12 + row * 1.66;
      const w = 2.84;
      const h = 1.52;

      addPanel(slide, { x, y, w, h, fill: HX.white, border: HX.border });
      slide.addText(
        [
          { text: `${m.num}  `, options: { bold: true, color: HX.royalBlue } },
          { text: m.name, options: { bold: true, color: HX.ink } },
        ],
        {
          x: x + 0.16,
          y: y + 0.10,
          w: w - 0.32,
          h: 0.30,
          fontFace: THEME.headFontFace,
          fontSize: 15.5,
          valign: "middle",
          margin: 0,
          isTextBox: true,
        }
      );
      slide.addImage(
        fitBox(m.tex, { x: x + 0.18, y: y + 0.44, w: w - 0.36, h: 0.44 })
      );
      slide.addText(m.desc, {
        x: x + 0.16,
        y: y + 0.94,
        w: w - 0.32,
        h: 0.50,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.12,
        margin: 0,
        isTextBox: true,
      });
    });

    addPanel(slide, { x: 0.55, y: 4.50, w: 8.90, h: 0.58, fill: HX.panelBg, border: HX.border });
    slide.addText(
      "Chuẩn Strict A*: Giữ nguyên dấu thanh (không tách dấu) · Stage 1 đo Mean Recall, Hit@0.5 & Multi-box Hit",
      {
        x: 0.72,
        y: 4.54,
        w: 8.56,
        h: 0.50,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        bold: true,
        color: HX.ink,
        align: "center",
        valign: "middle",
        margin: 0,
        isTextBox: true,
      }
    );
    slide.addNotes(
      "Toàn bộ 6 thước đo đánh giá hiển thị công thức toán học chuẩn LaTeX trên nền trắng đồng bộ."
    );
  }

  // =========================================================================
  // SECTION 2: PHƯƠNG PHÁP ĐỀ XUẤT FOVEAPROOF (Slides 6 - 11)
  // =========================================================================
  pres.addSection({ title: "Phương pháp" });

  // SLIDE 6: NGUYÊN TẮC THIẾT KẾ FOVEAPROOF (Uniform Cards + Large High-Contrast LaTeX Ink)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "NGUYÊN TẮC CỐT LÕI");
    addSlideTitle(slide, C, "Nguyên tắc Thiết kế FoveaProof");

    const topMetrics = [
      { x: 0.55, big: "0 Huấn luyện", sub: "Đóng băng Vintern-1B, không OCR ngoài" },
      { x: 3.58, big: "Tối ưu VRAM", sub: "Phù hợp máy yếu, giữ nguyên SDPA / FA2" },
      { x: 6.61, big: "4 Tham số", sub: "Khóa cố định, chống quá khớp dữ liệu test" },
    ];
    for (const m of topMetrics) {
      addPanel(slide, { x: m.x, y: 1.12, w: 2.84, h: 1.16, fill: HX.panelBg, border: HX.border });
      slide.addText(m.big, {
        x: m.x + 0.18,
        y: 1.22,
        w: 2.48,
        h: 0.36,
        fontFace: THEME.headFontFace,
        fontSize: 21,
        bold: true,
        color: HX.royalBlue,
        valign: "top",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(m.sub, {
        x: m.x + 0.18,
        y: 1.64,
        w: 2.48,
        h: 0.54,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        lineSpacingMultiple: 1.12,
        margin: 0,
        isTextBox: true,
      });
    }

    addPanel(slide, { x: 0.55, y: 2.46, w: 8.90, h: 2.66, fill: HX.panelBg, border: HX.border });
    slide.addText("4 Siêu tham số Cố định (Training-Free)", {
      x: 0.78,
      y: 2.58,
      w: 8.40,
      h: 0.34,
      fontFace: THEME.headFontFace,
      fontSize: 18,
      bold: true,
      color: HX.ink,
      margin: 0,
      isTextBox: true,
    });

    const params = [
      { x: 0.78, y: 3.04, texKey: "tex_tau_sal", desc: "Ngưỡng nổi bật tách Focus Map" },
      { x: 5.08, y: 3.04, texKey: "tex_p_ctx", desc: "Mở rộng lề 60% bảo vệ dấu thanh" },
      { x: 0.78, y: 4.04, texKey: "tex_lambda_cf", desc: "Trọng số giải mã tương phản" },
      { x: 5.08, y: 4.04, texKey: "tex_tau_len", desc: "Chuẩn hóa độ dài khi xếp hạng" },
    ];
    for (const p of params) {
      addPanel(slide, { x: p.x, y: p.y, w: 4.14, h: 0.88, fill: HX.white, border: HX.border });
      slide.addImage(fitBox(p.texKey, { x: p.x + 0.14, y: p.y + 0.14, w: 1.66, h: 0.60 }));
      slide.addText(p.desc, {
        x: p.x + 1.88,
        y: p.y + 0.10,
        w: 2.14,
        h: 0.68,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "middle",
        lineSpacingMultiple: 1.12,
        margin: 0,
        isTextBox: true,
      });
    }
    slide.addNotes(
      "Ba nguyên tắc thiết kế cùng 4 siêu tham số LaTeX kích thước lớn, màu mực tối thống nhất tránh rối thị giác."
    );
  }

  // SLIDE 7: QUÁ TRÌNH HÌNH THÀNH Ý TƯỞNG (Conceptual Hypotheses — NO Hardcoded Post-Hoc Spoilers!)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "HÌNH THÀNH Ý TƯỞNG ĐỀ XUẤT");
    addSlideTitle(slide, C, "Từ Hạn chế đến Ý tưởng Đề xuất");

    slide.addText("ĐIỂM NGHẼN QUAN SÁT", {
      x: 0.55,
      y: 1.04,
      w: 3.20,
      h: 0.22,
      fontFace: THEME.headFontFace,
      fontSize: 10.5,
      bold: true,
      color: HX.subtleText,
      margin: 0,
      isTextBox: true,
    });
    slide.addText("Ý TƯỞNG & GIẢ THUYẾT GIẢI PHÁP", {
      x: 4.13,
      y: 1.04,
      w: 5.32,
      h: 0.22,
      fontFace: THEME.headFontFace,
      fontSize: 10.5,
      bold: true,
      color: HX.royalBlue,
      margin: 0,
      isTextBox: true,
    });

    const flow = [
      {
        num: "01",
        problem: "Thu gọn ảnh làm mờ chi tiết chữ và dấu thanh",
        idea: "Thị lực tập trung cục bộ (Foveation)",
        detail: "Thay vì đọc toàn ảnh mờ, tự động tìm vùng nghi chứa chữ để phóng to riêng phần đó.",
      },
      {
        num: "02",
        problem: "Chú ý thô của VLM dễ bị kéo vào nền nhiễu",
        idea: "Tách vùng chữ bằng câu hỏi đối chứng",
        detail: "So sánh nơi mô hình nhìn khi đọc câu hỏi với khi mô tả chung để loại bỏ nền nhiễu.",
      },
      {
        num: "03",
        problem: "Phóng to mảnh rời dễ mất ngữ cảnh & đoán mò",
        idea: "Nhìn kép kết hợp khử thiên kiến ngôn ngữ",
        detail: "Giữ ảnh toàn cảnh song song vùng phóng to và trừ đi xu hướng đoán mò khi mù ảnh.",
      },
      {
        num: "04",
        problem: "Rủi ro bước đầu khoanh trượt vùng chữ đáp án",
        idea: "Tự kiểm chứng nhân quả trước khi chốt",
        detail: "Thử che mờ vùng đã chọn; chỉ ưu tiên kết quả phóng to nếu độ tự tin sụt giảm thật.",
      },
    ];

    flow.forEach((f, idx) => {
      const y = 1.32 + idx * 0.96;
      addPanel(slide, { x: 0.55, y, w: 3.22, h: 0.86, fill: HX.panelBg, border: HX.border });
      slide.addText(f.num, {
        x: 0.70,
        y: y + 0.14,
        w: 0.36,
        h: 0.58,
        fontFace: THEME.headFontFace,
        fontSize: 15,
        bold: true,
        color: HX.royalBlue,
        align: "left",
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(f.problem, {
        x: 1.08,
        y: y + 0.10,
        w: 2.56,
        h: 0.66,
        fontFace: THEME.headFontFace,
        fontSize: 14,
        bold: true,
        color: HX.ink,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });

      slide.addImage({ data: icons.arrowGray, x: 3.83, y: y + 0.31, w: 0.24, h: 0.24 });

      addPanel(slide, { x: 4.13, y, w: 5.32, h: 0.86, fill: HX.white, border: HX.border });
      slide.addText(f.idea, {
        x: 4.30,
        y: y + 0.08,
        w: 4.98,
        h: 0.28,
        fontFace: THEME.headFontFace,
        fontSize: 15.5,
        bold: true,
        color: HX.ink,
        valign: "top",
        margin: 0,
        isTextBox: true,
      });
      slide.addText(f.detail, {
        x: 4.30,
        y: y + 0.38,
        w: 4.98,
        h: 0.42,
        fontFace: THEME.bodyFontFace,
        fontSize: 14,
        color: HX.body,
        valign: "top",
        margin: 0,
        isTextBox: true,
      });
    });
    slide.addNotes(
      "Trình bày quá trình suy luận hình thành ý tưởng ở mức trực giác nguyên lý, trước khi đi vào thiết kế chi tiết kiến trúc 3 giai đoạn."
    );
  }

  // SLIDE 8: KIẾN TRÚC 3 GIAI ĐOẠN FOVEAPROOF (Enlarged Clean Full-Width Diagram without Border Clutter)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "KIẾN TRÚC TỔNG QUAN");
    addSlideTitle(slide, C, "Kiến trúc 3 Giai đoạn FoveaProof");

    slide.addImage(
      fitBox("fig2_full", { x: 0.22, y: 1.04, w: 9.56, h: 4.10 })
    );
    slide.addNotes(
      "Sơ đồ kiến trúc phóng to tối đa bề ngang trên nền trắng tinh, lược bỏ khung viền thừa và thẻ tóm tắt dưới đáy."
    );
  }

  // SLIDE 9: GIAI ĐOẠN 1: ĐỊNH VỊ FOCUS MAP (LaTeX Formulas + Uniform Surface)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "GIAI ĐOẠN 1 · ĐỊNH VỊ VÙNG CHỮ");
    addSlideTitle(slide, C, "Giai đoạn 1: Định vị Focus Map");

    // Card 1: Post-RoPE layers
    addPanel(slide, { x: 0.55, y: 1.12, w: 4.32, h: 1.06, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "01  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Hook post-RoPE 4 tầng", options: { bold: true, color: HX.ink } },
      ],
      { x: 0.72, y: 1.22, w: 3.98, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addText("Đọc xuôi tầng [14, 16, 18, 20], giữ nguyên SDPA / FA2.", {
      x: 0.72, y: 1.56, w: 3.98, h: 0.52, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    // Card 2: Relative attention & entropy weight LaTeX
    addPanel(slide, { x: 0.55, y: 2.30, w: 4.32, h: 1.36, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "02  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Triệt tiêu attention sink nền", options: { bold: true, color: HX.ink } },
      ],
      { x: 0.72, y: 2.38, w: 3.98, h: 0.28, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s1_rel", { x: 0.72, y: 2.70, w: 3.98, h: 0.42 }));
    slide.addText("Trọng số entropy lọc đầu chú ý nhiễu.", {
      x: 0.72, y: 3.18, w: 3.98, h: 0.36, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    // Card 3: Padding + secondary R2 LaTeX
    addPanel(slide, { x: 0.55, y: 3.78, w: 4.32, h: 1.32, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "03  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Mở rộng lề & vùng phụ", options: { bold: true, color: HX.ink } },
      ],
      { x: 0.72, y: 3.86, w: 3.98, h: 0.28, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s1_pad", { x: 0.72, y: 4.18, w: 3.70, h: 0.38 }));
    slide.addText("Bảo vệ dấu thanh; thêm vùng phụ trên 17.35% mẫu.", {
      x: 0.72, y: 4.62, w: 3.98, h: 0.38, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 5.06, y: 1.12, w: 4.39, h: 3.12, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("fig2_stage1_crop", { x: 5.14, y: 1.20, w: 4.23, h: 2.96 }));

    addPanel(slide, { x: 5.06, y: 4.36, w: 4.39, h: 0.74, fill: HX.panelBg, border: HX.border });
    slide.addText(
      [
        { text: "Mean Recall: ", options: { color: HX.ink, bold: false } },
        { text: "79.58%", options: { color: HX.royalBlue, bold: true } },
        { text: "  |  Hit@0.5: ", options: { color: HX.ink, bold: false } },
        { text: "80.03%", options: { color: HX.royalBlue, bold: true } },
      ],
      { x: 5.14, y: 4.42, w: 4.23, h: 0.30, fontFace: THEME.bodyFontFace, fontSize: 14, align: "center", valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addText("Multi-box Hit: 80.11% trên 1,222 câu hỏi", {
      x: 5.14, y: 4.74, w: 4.23, h: 0.28, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.muted, align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    slide.addNotes("Stage 1 định vị Focus Map bằng công thức Rel-Att chuẩn LaTeX, giữ nguyên tốc độ SDPA/FA2.");
  }

  // SLIDE 10: GIAI ĐOẠN 2: ĐA GÓC NHÌN & DEBIAS (Clean White Cards + LaTeX Visual-CD Formulas)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "GIAI ĐOẠN 2 · KHỬ THIÊN KIẾN NGÔN NGỮ");
    addSlideTitle(slide, C, "Giai đoạn 2: Đa góc nhìn & Debias");

    addPanel(slide, { x: 0.55, y: 1.12, w: 5.95, h: 3.96, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("demo_02_stage2", { x: 0.63, y: 1.20, w: 5.79, h: 3.80 }));

    // Top Right Card: Multiview
    addPanel(slide, { x: 6.68, y: 1.12, w: 2.77, h: 1.88, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "01  ", options: { bold: true, color: HX.royalBlue } },
        { text: "[Input + Crop]", options: { bold: true, color: HX.ink } },
      ],
      { x: 6.84, y: 1.24, w: 2.45, h: 0.30, fontFace: THEME.headFontFace, fontSize: 15.5, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s2_views", { x: 6.84, y: 1.60, w: 2.45, h: 0.32 }));
    slide.addText("Cấp 2–4 ô lưới cho vùng cắt ghép cùng ảnh gốc, giữ trọn ngữ cảnh.", {
      x: 6.84, y: 2.00, w: 2.45, h: 0.90, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", lineSpacingMultiple: 1.12, margin: 0, isTextBox: true,
    });

    // Bottom Right Card: Mean Image Debiasing
    addPanel(slide, { x: 6.68, y: 3.16, w: 2.77, h: 1.92, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "02  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Mean Image", options: { bold: true, color: HX.ink } },
      ],
      { x: 6.84, y: 3.28, w: 2.45, h: 0.30, fontFace: THEME.headFontFace, fontSize: 15.5, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s2_vcd", { x: 6.84, y: 3.64, w: 2.45, h: 0.32 }));
    slide.addText("Trừ xác suất ảnh mù Mean-RGB, đẩy đáp án đúng lên 97.7%.", {
      x: 6.84, y: 4.02, w: 2.45, h: 0.90, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", lineSpacingMultiple: 1.15, margin: 0, isTextBox: true,
    });
    slide.addNotes("Giai đoạn 2 trình bày bằng thẻ trắng chuẩn mực kèm công thức LaTeX cho đa góc nhìn và Visual-CD.");
  }

  // SLIDE 11: GIAI ĐOẠN 3: PHẢN THỰC & GATE (Uniform Clean Cards + LaTeX Scoring)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Phương pháp" });
    addSectionEyebrow(slide, "GIAI ĐOẠN 3 · KIỂM CHỨNG NHÂN QUẢ");
    addSlideTitle(slide, C, "Giai đoạn 3: Phản thực & Gate");

    addPanel(slide, { x: 0.55, y: 1.24, w: 5.20, h: 3.12, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("fig3_kv_cache", { x: 0.63, y: 1.32, w: 5.04, h: 2.96 }));
    slide.addText("Chấm điểm toàn chuỗi trong 1 lượt Forward (KV-Cache + Teacher-Forcing)", {
      x: 0.55,
      y: 4.46,
      w: 5.20,
      h: 0.44,
      fontFace: THEME.bodyFontFace,
      fontSize: 12,
      italic: true,
      color: HX.muted,
      align: "center",
      margin: 0,
      isTextBox: true,
    });

    // Right Cards: All 3 share consistent white panel styling (zero random navy/green/blue fill)
    addPanel(slide, { x: 5.94, y: 1.12, w: 3.51, h: 1.06, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "01  ", options: { bold: true, color: HX.royalBlue } },
        { text: "1× Prefill + 1 Forward", options: { bold: true, color: HX.ink } },
      ],
      { x: 6.10, y: 1.22, w: 3.19, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addText("Tái dùng Prefix KV-Cache chấm song song toàn chuỗi ứng viên.", {
      x: 6.10, y: 1.56, w: 3.19, h: 0.52, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 5.94, y: 2.30, w: 3.51, h: 1.32, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "02  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Zoom Confidence Gate", options: { bold: true, color: HX.ink } },
      ],
      { x: 6.10, y: 2.38, w: 3.19, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s3_gate", { x: 6.10, y: 2.72, w: 3.19, h: 0.32 }));
    slide.addText("Sụt tự tin → Keep Zoom (2.0×) trên 85.02% ca.", {
      x: 6.10, y: 3.10, w: 3.19, h: 0.44, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 5.94, y: 3.74, w: 3.51, h: 1.36, fill: HX.white, border: HX.border });
    slide.addText(
      [
        { text: "03  ", options: { bold: true, color: HX.royalBlue } },
        { text: "Output Consensus", options: { bold: true, color: HX.ink } },
      ],
      { x: 6.10, y: 3.82, w: 3.19, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16, valign: "middle", margin: 0, isTextBox: true }
    );
    slide.addImage(fitBox("tex_s3_mbr", { x: 6.10, y: 4.16, w: 3.19, h: 0.44 }));
    slide.addText("Hybrid MBR chốt đáp án (\"Báo Đà Nẵng\": 0.99).", {
      x: 6.10, y: 4.66, w: 3.19, h: 0.38, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });
    slide.addNotes("Stage 3 trình bày thống nhất trên nền trắng cùng công thức LaTeX cho Gate và điểm MBR.");
  }

  // =========================================================================
  // SECTION 3: THỰC NGHIỆM & 10 TEST CASE (Slides 12 - 16)
  // =========================================================================
  pres.addSection({ title: "Thực nghiệm & 10 Test Case" });

  // SLIDE 12: HIỆU NĂNG VƯỢT CÁC VLM 1B–8B (Unified Royal Blue + Slate Chart & Clean Stat Cards)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Thực nghiệm & 10 Test Case" });
    addSectionEyebrow(slide, "ĐỐI CHỨNG TRÊN 1,222 CÂU HỎI");
    addSlideTitle(slide, C, "Hiệu năng Vượt Các VLM 1B–8B");

    addPanel(slide, { x: 0.55, y: 1.12, w: 5.96, h: 3.96, fill: HX.white, border: HX.border });
    const labels = [
      "Aya-Vision-8B",
      "Vintern-1B (Gốc)",
      "EraX-VL-7B",
      "Qwen2.5-VL-3B",
      "AvisC (1B)",
      "Zoom-Contrast (1B)",
      "Vintern-1B V0",
      "FoveaProof (1B)",
    ];
    const chartData = [
      { name: "Token F1 (%)", labels, values: [22.59, 48.3, 51.69, 53.17, 56.02, 64.12, 70.19, 73.5] },
      { name: "Exact Match (%)", labels, values: [4.09, 15.22, 18.25, 23.65, 24.22, 36.99, 47.46, 51.64] },
    ];
    if (IS_GSLIDES) {
      const barImg = await renderBarChartPng();
      slide.addImage({ data: barImg, x: 0.65, y: 1.22, w: 5.76, h: 3.76 });
    } else {
      slide.addChart(pres.ChartType.bar, chartData, {
        x: 0.65,
        y: 1.22,
        w: 5.76,
        h: 3.76,
        barDir: "bar",
        barGrouping: "clustered",
        barGapWidthPct: 55,
        chartColors: [HX.chartBlue, HX.chartSlate],
        showLegend: true,
        legendPos: "t",
        legendFontFace: THEME.bodyFontFace,
        legendFontSize: 10.5,
        showValue: true,
        dataLabelPosition: "outEnd",
        dataLabelFormatCode: "0.0",
        dataLabelFontFace: THEME.bodyFontFace,
        dataLabelFontSize: 10,
        dataLabelColor: HX.ink,
        catAxisLabelFontFace: THEME.bodyFontFace,
        catAxisLabelFontSize: 10.5,
        catAxisLabelColor: HX.ink,
        valAxisLabelFontFace: THEME.bodyFontFace,
        valAxisLabelFontSize: 10,
        valAxisLabelColor: HX.muted,
        valAxisMinVal: 0,
        valAxisMaxVal: 86,
        valAxisMajorUnit: 20,
        valGridLine: { color: HX.borderLight, size: 0.5 },
        catGridLine: { style: "none" },
        showTitle: false,
      });
    }

    // 3 Consistent Clean Typographic KPI Blocks (no navy/green/blue rainbow fills)
    addPanel(slide, { x: 6.72, y: 1.12, w: 2.73, h: 1.44, fill: HX.panelBg, border: HX.border });
    slide.addText("73.50% F1", {
      x: 6.90, y: 1.22, w: 2.37, h: 0.42, fontFace: THEME.headFontFace, fontSize: 25, bold: true, color: HX.royalBlue, valign: "top", margin: 0, isTextBox: true,
    });
    slide.addText("51.64% Exact Match · Đỉnh cả 5 thước đo trên 400 ảnh", {
      x: 6.90, y: 1.72, w: 2.37, h: 0.74, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", lineSpacingMultiple: 1.15, margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 6.72, y: 2.72, w: 2.73, h: 1.10, fill: HX.white, border: HX.border });
    slide.addText("+25.2% Token F1", {
      x: 6.90, y: 2.82, w: 2.37, h: 0.34, fontFace: THEME.headFontFace, fontSize: 18, bold: true, color: HX.ink, valign: "top", margin: 0, isTextBox: true,
    });
    slide.addText("+36.4% Exact Match so với Vintern-1B gốc", {
      x: 6.90, y: 3.22, w: 2.37, h: 0.54, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 6.72, y: 3.98, w: 2.73, h: 1.10, fill: HX.white, border: HX.border });
    slide.addText("Vượt VLM 7B–8B", {
      x: 6.90, y: 4.08, w: 2.37, h: 0.34, fontFace: THEME.headFontFace, fontSize: 18, bold: true, color: HX.ink, valign: "top", margin: 0, isTextBox: true,
    });
    slide.addText("+21.8% F1 trên EraX-7B · +9.4% Zoom-C", {
      x: 6.90, y: 4.48, w: 2.37, h: 0.54, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
    });
    slide.addNotes("Biểu đồ sử dụng 1 màu nhấn Royal Blue cho Token F1 + Slate trung tính cho Exact Match; 3 thẻ chỉ số dùng nền đồng nhất.");
  }

  // SLIDE 13: BẢNG KẾT QUẢ BENCHMARK ĐẦY ĐỦ 14 MÔ HÌNH (NO VQA Acc Column, DeepMind Style)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Thực nghiệm & 10 Test Case" });
    addSectionEyebrow(slide, "BẢNG ĐỐI CHỨNG ĐỊNH LƯỢNG · 1,222 CÂU HỎI");
    addSlideTitle(slide, C, "Bảng Kết quả trên ViTextVQA");

    const noB = { type: "none" };
    const rowRule = { pt: 0.5, color: HX.borderLight };
    const splitRule = { pt: 1.0, color: HX.border };
    const hdrRule = { pt: 1.25, color: HX.ruleDark };
    const winEdge = { pt: 1.25, color: HX.royalBlue };
    const cB = [noB, noB, rowRule, noB];
    const sB = [noB, noB, splitRule, noB];
    const hB = [noB, noB, hdrRule, noB];

    const benchRows = [
      ["Aya-Vision-8B", "22.59", "19.80", "21.20", "4.09", "12.94", false, false],
      ["EraX-VL-2B-V1.5", "34.38", "51.88", "43.13", "1.55", "10.22", false, false],
      ["ED / FastED (1B)", "42.19", "39.61", "40.90", "13.67", "27.72", false, false],
      ["Vintern-3B-beta", "44.82", "62.36", "53.59", "10.64", "22.15", false, false],
      ["Vintern-1B-v3_5 (Mô hình nền gốc)", "48.30", "57.69", "52.99", "15.22", "30.01", false, false],
      ["ZoomEye (1B)", "50.49", "50.57", "50.53", "21.11", "37.75", false, false],
      ["Qwen2.5-VL-7B-Instruct", "51.11", "62.03", "56.57", "16.94", "31.93", false, false],
      ["EraX-VL-7B-V1.5", "51.69", "61.87", "56.78", "18.25", "33.24", false, false],
      ["Qwen2.5-VL-3B-Instruct", "53.17", "56.55", "54.86", "23.65", "39.23", false, false],
      ["PAI (1B)", "54.28", "59.41", "56.85", "23.40", "41.24", false, false],
      ["AvisC (1B)", "56.02", "55.73", "55.88", "24.22", "45.09", false, false],
      ["Zoom-Contrast (1B)", "64.12", "62.19", "63.16", "36.99", "55.55", true, false],
      ["Vintern-1B-v3_5 (V0 Concise Baseline)", "70.19", "60.64", "65.42", "47.46", "65.99", false, false],
      ["FoveaProof (Đề xuất, 1B)", "73.50", "64.65", "69.08", "51.64", "68.12", false, true],
    ];

    const tblRows = [
      [
        { text: "Mô hình / Phương pháp (%)", options: { bold: true, color: HX.ink, align: "left", border: hB, fill: { color: HX.white } } },
        { text: "Token F1", options: { bold: true, color: HX.ink, align: "center", border: hB, fill: { color: HX.white } } },
        { text: "Substring", options: { bold: true, color: HX.ink, align: "center", border: hB, fill: { color: HX.white } } },
        { text: "Composite", options: { bold: true, color: HX.ink, align: "center", border: hB, fill: { color: HX.white } } },
        { text: "Exact Match", options: { bold: true, color: HX.ink, align: "center", border: hB, fill: { color: HX.white } } },
        { text: "ANLS", options: { bold: true, color: HX.ink, align: "center", border: hB, fill: { color: HX.white } } },
      ],
    ];

    for (const [name, f1, sub, comp, em, anls, hasSplit, isWin] of benchRows) {
      const rowFill = isWin ? HX.winFill : HX.white;
      const baseBorder = isWin ? [winEdge, noB, winEdge, noB] : hasSplit ? sB : cB;
      const firstBorder = isWin ? [winEdge, noB, winEdge, winEdge] : baseBorder;
      const lastBorder = isWin ? [winEdge, winEdge, winEdge, noB] : baseBorder;
      const nameColor = isWin ? HX.royalBlue : HX.ink;
      const numColor = isWin ? HX.ink : HX.body;
      tblRows.push([
        { text: name, options: { bold: isWin, color: nameColor, align: "left", border: firstBorder, fill: { color: rowFill } } },
        { text: f1, options: { bold: isWin, color: numColor, align: "center", border: baseBorder, fill: { color: rowFill } } },
        { text: sub, options: { bold: isWin, color: numColor, align: "center", border: baseBorder, fill: { color: rowFill } } },
        { text: comp, options: { bold: isWin, color: numColor, align: "center", border: baseBorder, fill: { color: rowFill } } },
        { text: em, options: { bold: isWin, color: numColor, align: "center", border: baseBorder, fill: { color: rowFill } } },
        { text: anls, options: { bold: isWin, color: numColor, align: "center", border: lastBorder, fill: { color: rowFill } } },
      ]);
    }

    const rowH = new Array(15).fill(0.242);
    rowH[0] = 0.270;
    slide.addTable(tblRows, {
      x: 0.55,
      y: 1.02,
      w: 8.90,
      colW: [3.45, 1.09, 1.09, 1.09, 1.09, 1.09],
      rowH,
      fontFace: THEME.bodyFontFace,
      fontSize: 10.5,
      valign: "middle",
      margin: [0.005, 0.06, 0.005, 0.06],
    });

    slide.addText(
      "Chuẩn Strict A* (400 ảnh / 1,222 câu) · Trần Pool Oracle 1B: 82.29% F1 · Chỉ 5.48% lỗi thị giác thuần.",
      {
        x: 0.55,
        y: 4.98,
        w: 8.90,
        h: 0.24,
        fontFace: THEME.bodyFontFace,
        fontSize: 10,
        color: HX.muted,
        align: "left",
        valign: "middle",
        margin: 0,
        isTextBox: true,
      }
    );
    slide.addNotes(
      "Bảng benchmark đầy đủ 14 mô hình từ Bao_Cao_FoveaProof_ViTextVQA.md (đã bỏ cột VQA Acc), trình bày sạch chuẩn DeepMind."
    );
  }

  // SLIDE 14: TEST CASE 1–4 (Enlarged Scene + Ultra-Tight Zoom, Clean Uniform White Cards)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Thực nghiệm & 10 Test Case" });
    addSectionEyebrow(slide, "10 TEST CASE THỰC TẾ · PHẦN 1/3");
    addSlideTitle(slide, C, "Test Case 1–4: V0 Sai vs Đúng");

    const cases14 = [
      { title: "Ca 1 · 2709.jpg", delta: "Δ +14.7", scene: "case01_scene", zoom: "case01_zoom", v0: "V0: Báo Đàn Ang", fp: "FP: Báo Đà Nẵng" },
      { title: "Ca 2 · 3628.jpg", delta: "Δ +48.6", scene: "case02_scene", zoom: "case02_zoom", v0: "V0: Bánh đa cá đỏ đồng", fp: "FP: Bánh đa cá rô đồng" },
      { title: "Ca 3 · 2617.jpg", delta: "Δ +42.9", scene: "case03_scene", zoom: "case03_zoom", v0: "V0: Ăm áp như lòng me", fp: "FP: ẤM ÁP NHƯ LÒNG MẸ" },
      { title: "Ca 4 · 874.jpg", delta: "Δ +35.8", scene: "case04_scene", zoom: "case04_zoom", v0: "V0: 58 KP7, Thông Nhất", fp: "FP: 59 KP7, Thống Nhất" },
    ];

    cases14.forEach((c, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const x = 0.48 + col * 4.56;
      const y = 1.04 + row * 2.09;
      const w = 4.44;
      const h = 2.01;

      addPanel(slide, { x, y, w, h, fill: HX.white, border: HX.border });
      slide.addText(c.title, {
        x: x + 0.14, y: y + 0.07, w: 3.10, h: 0.26, fontFace: THEME.headFontFace, fontSize: 14.5, bold: true, color: HX.ink, valign: "middle", margin: 0, isTextBox: true,
      });
      addPanel(slide, { x: x + w - 0.94, y: y + 0.07, w: 0.80, h: 0.24, fill: HX.badgeWinBg, border: HX.badgeWinBorder, radius: 0.08 });
      slide.addText(c.delta, {
        x: x + w - 0.94, y: y + 0.07, w: 0.80, h: 0.24, fontFace: THEME.headFontFace, fontSize: 10.5, bold: true, color: HX.semanticGreen, align: "center", valign: "middle", margin: 0, isTextBox: true,
      });

      // Clean 2-slot V0 / FP band with zero collision onto enlarged images below
      slide.addText(c.v0, {
        x: x + 0.14, y: y + 0.34, w: 2.04, h: 0.44, fontFace: THEME.bodyFontFace, fontSize: 13.5, color: HX.semanticRed, valign: "top", lineSpacingMultiple: 1.05, margin: 0, isTextBox: true,
      });
      slide.addText(c.fp, {
        x: x + 2.24, y: y + 0.34, w: 2.06, h: 0.44, fontFace: THEME.bodyFontFace, fontSize: 13.5, bold: true, color: HX.semanticGreen, valign: "top", lineSpacingMultiple: 1.05, margin: 0, isTextBox: true,
      });

      // Enlarged Scene + Enlarged Tight Zoom cleanly clearing text above
      slide.addImage(fitBox(c.scene, { x: x + 0.14, y: y + 0.85, w: 1.72, h: 1.08 }));
      slide.addImage(fitBox(c.zoom, { x: x + 1.94, y: y + 0.85, w: 2.36, h: 1.08 }));
    });
    slide.addNotes(
      "Bốn test case đầu tiên đã phóng đại riêng ảnh phóng to ROI sát vùng chữ và sử dụng nền trắng thống nhất."
    );
  }

  // SLIDE 15: TEST CASE 5–7 (Vertical Stacked Scene + HUGE 2.72"-Wide Zoom Crops)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Thực nghiệm & 10 Test Case" });
    addSectionEyebrow(slide, "10 TEST CASE THỰC TẾ · PHẦN 2/3");
    addSlideTitle(slide, C, "Test Case 5–7: Biển số & Hotline");

    const cases57 = [
      { title: "Ca 5 · 3605.jpg", delta: "Δ +21.0", scene: "case05_scene", zoom: "case05_zoom", q: "Hỏi: Biển số xe tải vàng?", v0: "V0: 60B13K3", fp: "FP: 60C-181.36" },
      { title: "Ca 6 · 1695.jpg", delta: "Δ +15.2", scene: "case06_scene", zoom: "case06_zoom", q: "Hỏi: Số ĐT nhà thuốc?", v0: "V0: 1800 628", fp: "FP: 1800 6928" },
      { title: "Ca 7 · 1671.jpg", delta: "Δ +9.1", scene: "case07_scene", zoom: "case07_zoom", q: "Hỏi: Biển số xe gắn máy?", v0: "V0: 29-H1 465.5", fp: "FP: 49-H1 066.57" },
    ];

    cases57.forEach((c, idx) => {
      const x = 0.48 + idx * 3.06;
      const y = 1.06;
      const w = 2.92;
      const h = 4.08;

      addPanel(slide, { x, y, w, h, fill: HX.white, border: HX.border });
      slide.addText(c.title, {
        x: x + 0.14, y: y + 0.10, w: 1.80, h: 0.26, fontFace: THEME.headFontFace, fontSize: 14.5, bold: true, color: HX.ink, valign: "middle", margin: 0, isTextBox: true,
      });
      addPanel(slide, { x: x + w - 0.90, y: y + 0.11, w: 0.76, h: 0.24, fill: HX.badgeWinBg, border: HX.badgeWinBorder, radius: 0.08 });
      slide.addText(c.delta, {
        x: x + w - 0.90, y: y + 0.11, w: 0.76, h: 0.24, fontFace: THEME.headFontFace, fontSize: 10, bold: true, color: HX.semanticGreen, align: "center", valign: "middle", margin: 0, isTextBox: true,
      });

      // Vertical stack uses FULL 2.68" width for both Scene AND Zoom Crop!
      slide.addImage(fitBox(c.scene, { x: x + 0.12, y: y + 0.44, w: 2.68, h: 1.44 }));
      slide.addImage(fitBox(c.zoom, { x: x + 0.12, y: y + 1.94, w: 2.68, h: 1.06 }));

      slide.addText(c.q, {
        x: x + 0.14, y: y + 3.08, w: 2.64, h: 0.30, fontFace: THEME.bodyFontFace, fontSize: 14, italic: true, color: HX.muted, valign: "middle", margin: 0, isTextBox: true,
      });
      slide.addText(c.v0, {
        x: x + 0.14, y: y + 3.40, w: 2.64, h: 0.28, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.semanticRed, valign: "middle", margin: 0, isTextBox: true,
      });
      slide.addText(c.fp, {
        x: x + 0.14, y: y + 3.70, w: 2.64, h: 0.30, fontFace: THEME.bodyFontFace, fontSize: 14.5, bold: true, color: HX.semanticGreen, valign: "middle", margin: 0, isTextBox: true,
      });
    });
    slide.addNotes(
      "Xếp dọc Ảnh toàn cảnh phía trên và Vùng phóng to toàn chiều rộng phía dưới giúp phóng to biển số và số tổng đài hơn gấp đôi."
    );
  }

  // SLIDE 16: TEST CASE 8–10 (Expanded Left Scene + MASSIVE 3.24"-Wide Zoom Crops)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Thực nghiệm & 10 Test Case" });
    addSectionEyebrow(slide, "10 TEST CASE THỰC TẾ · PHẦN 3/3");
    addSlideTitle(slide, C, "Test Case 8–10: Email & Dấu thanh");

    const cases810 = [
      { title: "Ca 8 · 1321.jpg", delta: "Δ +17.8", scene: "case08_scene", zoom: "case08_zoom", q: "Hỏi: Địa chỉ email công ty?", v0: "V0: inthuanphong@gmail.com", fp: "FP: inanthuanphong@gmail.com" },
      { title: "Ca 9 · 1212.jpg", delta: "Δ +21.4", scene: "case09_scene", zoom: "case09_zoom", q: "Hỏi: Tên bức hình là gì?", v0: "V0: Tôi muốn cô đơn", fp: "FP: Tôi không muốn cô đơn" },
      { title: "Ca 10 · 2841.jpg", delta: "Δ +28.6", scene: "case10_scene", zoom: "case10_zoom", q: "Hỏi: 8m là độ dài gì của cầu?", v0: "V0: Chiều rộng không che", fp: "FP: Chiều rộng khống chế" },
    ];

    cases810.forEach((c, idx) => {
      const y = 1.06 + idx * 1.38;
      const h = 1.28;
      addPanel(slide, { x: 0.48, y, w: 9.04, h, fill: HX.white, border: HX.border });

      // Wide visual strip on the left (5.32" wide total)
      slide.addImage(fitBox(c.scene, { x: 0.56, y: y + 0.06, w: 2.00, h: 1.16 }));
      slide.addImage(fitBox(c.zoom, { x: 2.64, y: y + 0.06, w: 3.24, h: 1.16 }));

      // Right structured readout
      slide.addText(c.title, {
        x: 6.00, y: y + 0.08, w: 2.40, h: 0.26, fontFace: THEME.headFontFace, fontSize: 14.5, bold: true, color: HX.ink, valign: "middle", margin: 0, isTextBox: true,
      });
      addPanel(slide, { x: 8.56, y: y + 0.08, w: 0.82, h: 0.24, fill: HX.badgeWinBg, border: HX.badgeWinBorder, radius: 0.08 });
      slide.addText(c.delta, {
        x: 8.56, y: y + 0.08, w: 0.82, h: 0.24, fontFace: THEME.headFontFace, fontSize: 10.5, bold: true, color: HX.semanticGreen, align: "center", valign: "middle", margin: 0, isTextBox: true,
      });

      slide.addText(c.q, {
        x: 6.00, y: y + 0.36, w: 3.40, h: 0.26, fontFace: THEME.bodyFontFace, fontSize: 14, italic: true, color: HX.muted, valign: "top", margin: 0, isTextBox: true,
      });
      slide.addText(c.v0, {
        x: 6.00, y: y + 0.65, w: 3.40, h: 0.26, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.semanticRed, valign: "top", margin: 0, isTextBox: true,
      });
      slide.addText(c.fp, {
        x: 6.00, y: y + 0.94, w: 3.40, h: 0.28, fontFace: THEME.bodyFontFace, fontSize: 14, bold: true, color: HX.semanticGreen, valign: "top", margin: 0, isTextBox: true,
      });
    });
    slide.addNotes(
      "Dải ngang dành 5.32 inch cho cặp ảnh và thu gọn khung text bên phải để ảnh zoom email và biển báo đạt độ rõ tối đa."
    );
  }

  // =========================================================================
  // SECTION 4: DEMO & KẾT LUẬN (Slides 17 - 19)
  // =========================================================================
  pres.addSection({ title: "Demo & Kết luận" });

  // SLIDE 17: ỨNG DỤNG DEMO 4 TRANG (Unified White Modules — Zero Pastel Cycling)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Demo & Kết luận" });
    addSectionEyebrow(slide, "HỆ THỐNG TRÌNH DIỄN STREAMLIT");
    addSlideTitle(slide, C, "Ứng dụng Demo 4 Trang");

    addPanel(slide, { x: 0.55, y: 1.12, w: 5.28, h: 3.94, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("demo_01_full", { x: 0.63, y: 1.20, w: 5.12, h: 3.78 }));

    const modules = [
      { num: "01", title: "Interactive Demo", desc: "6 mẫu & lọc 1,222 câu hỏi." },
      { num: "02", title: "Method Architecture", desc: "3 bước & 4 siêu tham số." },
      { num: "03", title: "Benchmark Analytics", desc: "Đối chứng 14 mô hình." },
      { num: "04", title: "Live GPU Sandbox", desc: "Suy luận GPU trực tiếp." },
    ];
    modules.forEach((m, idx) => {
      const my = 1.12 + idx * 1.00;
      addPanel(slide, { x: 6.02, y: my, w: 3.43, h: 0.90, fill: HX.white, border: HX.border });
      slide.addText(m.num, {
        x: 6.18, y: my + 0.14, w: 0.42, h: 0.62, fontFace: THEME.headFontFace, fontSize: 16, bold: true, color: HX.royalBlue, valign: "middle", margin: 0, isTextBox: true,
      });
      slide.addText(m.title, {
        x: 6.62, y: my + 0.12, w: 2.70, h: 0.30, fontFace: THEME.headFontFace, fontSize: 15.5, bold: true, color: HX.ink, valign: "top", margin: 0, isTextBox: true,
      });
      slide.addText(m.desc, {
        x: 6.62, y: my + 0.46, w: 2.70, h: 0.34, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
      });
    });
    slide.addNotes(
      "Ứng dụng demo Streamlit 4 trang hiển thị thống nhất theo hệ màu trắng + số thứ tự xanh nhấn."
    );
  }

  // SLIDE 18: CHẠY CỤC BỘ 1.77 GB VRAM (Unified Clean Cards)
  {
    const slide = pres.addSlide({ masterName: "CONTENT_WHITE", sectionTitle: "Demo & Kết luận" });
    addSectionEyebrow(slide, "THỰC THI CỤC BỘ TRÊN GPU LAPTOP");
    addSlideTitle(slide, C, "Chạy Cục bộ Chỉ 1.77 GB VRAM");

    addPanel(slide, { x: 0.55, y: 1.10, w: 4.30, h: 2.58, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("demo_06_livegpu", { x: 0.61, y: 1.16, w: 4.18, h: 2.46 }));
    slide.addText("Live GPU: Sửa đúng \"Bánh đa cá rô đồng\" (11.97s)", {
      x: 0.55, y: 3.74, w: 4.30, h: 0.28, fontFace: THEME.bodyFontFace, fontSize: 11.5, italic: true, color: HX.muted, align: "center", margin: 0, isTextBox: true,
    });

    addPanel(slide, { x: 5.15, y: 1.10, w: 4.30, h: 2.58, fill: HX.white, border: HX.border });
    slide.addImage(fitBox("demo_03_stage3", { x: 5.21, y: 1.16, w: 4.18, h: 2.46 }));
    slide.addText("Stage 3: Blurred ROI sụt 8.6%, Keep Zoom & Consensus 0.99", {
      x: 5.15, y: 3.74, w: 4.30, h: 0.28, fontFace: THEME.bodyFontFace, fontSize: 11.5, italic: true, color: HX.muted, align: "center", margin: 0, isTextBox: true,
    });

    const hwCards = [
      { x: 0.55, title: "RTX 3050 Ti Laptop", desc: "Chạy cục bộ mượt mà trên GPU phổ thông." },
      { x: 3.63, title: "1.77 GB VRAM", desc: "Nạp Vintern-1B (bf16) giữ nguyên SDPA." },
      { x: 6.71, title: "Khởi động 9.8s", desc: "Warm-up chỉ mất 1.4s." },
    ];
    for (const hw of hwCards) {
      addPanel(slide, { x: hw.x, y: 4.14, w: 2.74, h: 0.96, fill: HX.panelBg, border: HX.border });
      slide.addText(hw.title, {
        x: hw.x + 0.16, y: 4.22, w: 2.42, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16.5, bold: true, color: HX.ink, valign: "top", margin: 0, isTextBox: true,
      });
      slide.addText(hw.desc, {
        x: hw.x + 0.16, y: 4.58, w: 2.42, h: 0.44, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
      });
    }
    slide.addNotes(
      "Ứng dụng chạy thực tế trên RTX 3050 Ti Laptop GPU với 3 thẻ thông số đồng nhất về nền và chữ."
    );
  }

  // SLIDE 19: KẾT LUẬN & HƯỚNG PHÁT TRIỂN (Consistent Restrained Closing)
  {
    const slide = pres.addSlide({ masterName: "COVER_WHITE", sectionTitle: "Demo & Kết luận" });
    addSectionEyebrow(slide, "TỔNG KẾT · FOVEAPROOF", 0.55, 0.22);

    slide.addText("Kết luận & Hướng phát triển", {
      x: 0.55,
      y: 0.48,
      w: 8.95,
      h: 0.54,
      fontFace: THEME.headFontFace,
      fontSize: 36,
      bold: true,
      color: C.text1,
      valign: "top",
      margin: 0,
      isTextBox: true,
    });

    const takeaways = [
      { num: "01", y: 1.24, title: "Nhẹ & Không huấn luyện lại", body: "Một mô hình Vintern-1B đóng băng, 4 siêu tham số cố định, chỉ 1.77 GB VRAM suy luận." },
      { num: "02", y: 2.30, title: "Đỉnh toàn bộ thước đo ViTextVQA", body: "Đạt 73.50% Token F1 và 51.64% Exact Match, vượt cả các mô hình VLM 7B–8B." },
      { num: "03", y: 3.36, title: "Mở rộng đa ngôn ngữ & cảnh động", body: "Ứng dụng Streamlit sẵn sàng trình diễn; hướng tới xử lý đa khung hình video." },
    ];
    for (const tk of takeaways) {
      addPanel(slide, { x: 0.55, y: tk.y, w: 5.58, h: 0.92, fill: HX.white, border: HX.border });
      slide.addText(tk.num, {
        x: 0.72, y: tk.y + 0.14, w: 0.42, h: 0.64, fontFace: THEME.headFontFace, fontSize: 18, bold: true, color: HX.royalBlue, valign: "middle", margin: 0, isTextBox: true,
      });
      slide.addText(tk.title, {
        x: 1.18, y: tk.y + 0.10, w: 4.78, h: 0.30, fontFace: THEME.headFontFace, fontSize: 16.5, bold: true, color: HX.ink, valign: "top", margin: 0, isTextBox: true,
      });
      slide.addText(tk.body, {
        x: 1.18, y: tk.y + 0.44, w: 4.78, h: 0.42, fontFace: THEME.bodyFontFace, fontSize: 14, color: HX.body, valign: "top", margin: 0, isTextBox: true,
      });
    }

    addPanel(slide, { x: 0.55, y: 4.50, w: 5.58, h: 0.54, fill: HX.panelBg, border: HX.royalBlue, lineWidth: 1.0 });
    slide.addText("Xin cảm ơn TS. Phùng Thế Bảo & Hội đồng · Q&A", {
      x: 0.72,
      y: 4.55,
      w: 5.24,
      h: 0.44,
      fontFace: THEME.headFontFace,
      fontSize: 14.5,
      bold: true,
      color: HX.royalBlue,
      align: "center",
      valign: "middle",
      margin: 0,
      isTextBox: true,
    });

    slide.addImage(
      fitBox("conclusion_lens_check", { x: 6.45, y: 1.24, w: 3.00, h: 3.74 })
    );
    slide.addNotes(
      "Tổng kết 3 đóng góp chính của FoveaProof và phần hỏi đáp cùng TS. Phùng Thế Bảo."
    );
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyTheme(OUT_PPTX, THEME);
  console.log(`Generated & themed: ${OUT_PPTX}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
