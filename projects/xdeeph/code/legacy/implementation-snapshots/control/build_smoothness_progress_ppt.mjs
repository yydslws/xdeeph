import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = process.cwd();
const skillDir = process.env.SKILL_DIR;
const runtimePython = process.env.RUNTIME_PYTHON;
const finalPptx = path.join(workspaceDir, "outputs", "xDeepH_smoothness_progress_2026-09-27_visual_rebuild_v9.pptx");
const stagingDir = path.join(workspaceDir, ".ppt-build");
const circlePath = path.join(
  workspaceDir,
  "figures",
  "smoothness-progress-2026-09-27",
  "09_cri3_onsite_rotation_representative.png",
);

if (!path.isAbsolute(skillDir ?? "") || !path.isAbsolute(runtimePython ?? "")) {
  throw new Error("SKILL_DIR and RUNTIME_PYTHON must be absolute paths");
}

const { resolvePresentationFont, applyPresentationChartFont, finalizePresentation } = await import(
  pathToFileURL(path.join(skillDir, "container_tools", "artifact_tool_utils.mjs")).href,
);

await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(finalPptx), { recursive: true });

const font = resolvePresentationFont();
const C = {
  ink: "#102A43",
  muted: "#52606D",
  paper: "#F7FAFC",
  rule: "#D9E2EC",
  blue: "#0F766E",
  blueLight: "#D7F2EE",
  orange: "#C05621",
  orangeLight: "#FCE8D8",
  yellow: "#FFF4C2",
  dark: "#142735",
  white: "#FFFFFF",
  grayFill: "#EDF2F7",
};

const cri3 = [
  [1, "wide-batch-4", "8.3753e-05", "2.1163e-03", "1.3157e-01", "4.5267e-02", "5.4183e-02", "1.7318e-01"],
  [2, "basis-bessel-c4", "8.3217e-05", "2.1355e-03", "9.9133e-02", "3.4468e-02", "3.5121e-02", "2.4885e-01"],
  [3, "basis-bessel-c3", "8.4840e-05", "2.4715e-03", "3.9458e-02", "1.4800e-02", "1.5134e-02", "2.6119e-01"],
  [4, "basis-bessel-c2", "8.5129e-05", "2.5048e-03", "5.9481e-02", "2.1497e-02", "2.2230e-02", "2.6366e-01"],
  [5, "basis-gaussian-c3", "8.2131e-05", "2.6800e-03", "5.2971e-02", "1.9444e-02", "2.0128e-02", "2.7150e-01"],
  [6, "irreps-wide", "8.6865e-05", "2.8178e-03", "8.3927e-02", "2.9854e-02", "3.1463e-02", "2.6581e-01"],
  [7, "basis-gaussian-c6", "8.2060e-05", "2.9990e-03", "4.0337e-02", "1.5445e-02", "1.6749e-02", "2.5879e-01"],
  [8, "wide-blocks-5", "8.2673e-05", "3.2839e-03", "4.4858e-02", "1.7142e-02", "1.7551e-02", "2.7191e-01"],
  [9, "basis-gaussian-c2", "8.2340e-05", "3.8606e-03", "5.9328e-02", "2.2350e-02", "2.3183e-02", "2.7087e-01"],
];

const nibr2 = [
  [1, "basis-gaussian-c2", "5.6132e-05", "2.1113e-04", "1.4090e-01", "4.7109e-02", "4.9078e-02", "1.1608e-02"],
  [2, "basis-bessel-c4", "5.5399e-05", "2.1993e-04", "1.4448e-01", "4.8307e-02", "5.0720e-02", "1.0744e-02"],
  [3, "basis-bessel-c2", "5.6751e-05", "2.3055e-04", "2.0821e-01", "6.9556e-02", "7.1261e-02", "1.1273e-02"],
  [4, "basis-bessel-c3", "5.3734e-05", "2.5093e-04", "2.0094e-01", "6.7148e-02", "6.8552e-02", "1.1292e-02"],
  [5, "basis-gaussian-c3", "5.8199e-05", "2.8401e-04", "2.0634e-01", "6.8970e-02", "7.0584e-02", "9.9838e-03"],
];

const cri3Display = [
  cri3[0], cri3[1], cri3[2], cri3[3], cri3[6],
  ["--", "baseline", "1.0019e-04", "--", "--", "--", "--", "--"],
];
const nibr2Display = [
  nibr2[0], nibr2[1], nibr2[2], nibr2[3],
  ["--", "baseline", "8.2161e-05", "--", "--", "--", "--", "--"],
];

const cri3Scatter = {
  labels: ["wide-batch-4", "basis-bessel-c4", "basis-bessel-c3", "basis-bessel-c2", "basis-gaussian-c3", "irreps-wide", "basis-gaussian-c6", "wide-blocks-5", "basis-gaussian-c2"],
  x: [8.375276, 8.321677, 8.483982, 8.512860, 8.213123, 8.686546, 8.205951, 8.267267, 8.234003],
  y: [2.116306, 2.135455, 2.471456, 2.504759, 2.680011, 2.817812, 2.998991, 3.283858, 3.860612],
  gate: 9.026546,
};
const nibr2Scatter = {
  labels: ["basis-gaussian-c2", "basis-bessel-c4", "basis-bessel-c2", "basis-bessel-c3", "basis-gaussian-c3"],
  x: [5.613246, 5.539935, 5.675083, 5.373449, 5.819885],
  y: [2.111268, 2.199290, 2.305501, 2.509304, 2.840100],
  gate: 5.910794,
};

const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

function addText(slide, text, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: font,
    fontSize: 20,
    color: C.ink,
    autoFit: "shrinkText",
    ...style,
  };
  return shape;
}

function addRect(slide, left, top, width, height, fill, line = "none", radius = 0) {
  return slide.shapes.add({
    geometry: "rect",
    position: { left, top, width, height },
    fill,
    line: line === "none" ? { fill: "none", width: 0 } : { style: "solid", fill: line, width: 1 },
    ...(radius ? { borderRadius: radius } : {}),
  });
}

function baseSlide(title, index) {
  const slide = presentation.slides.add();
  slide.background.fill = C.paper;
  addRect(slide, 56, 100, 1168, 1, C.rule);
  addText(slide, title, 56, 36, 970, 48, { fontSize: 32, bold: true, color: C.ink });
  addText(slide, String(index).padStart(2, "0"), 1160, 42, 64, 28, { fontSize: 15, bold: true, color: C.muted, alignment: "right" });
  return slide;
}

function notes(slide, text) {
  slide.speakerNotes.textFrame.setText(text);
}

function addLine(slide, left, top, width, height, color, widthPx = 2, dash = "solid") {
  if (width === 0) {
    return slide.shapes.add({
      geometry: "line",
      position: { left, top, width: 1, height: Math.max(1, Math.abs(height)) },
      fill: "none",
      line: { style: dash, fill: color, width: widthPx },
    });
  }
  if (height === 0) {
    return slide.shapes.add({
      geometry: "line",
      position: { left, top, width: Math.max(1, Math.abs(width)), height: 1 },
      fill: "none",
      line: { style: dash, fill: color, width: widthPx },
    });
  }
  const length = Math.max(1, Math.hypot(width, height));
  const shape = slide.shapes.add({
    geometry: "line",
    position: {
      left: left + width / 2 - length / 2,
      top: top + height / 2 - 0.5,
      width: length,
      height: 1,
    },
    fill: "none",
    line: { style: dash, fill: color, width: widthPx },
  });
  shape.rotation = Math.atan2(height, width) * 180 / Math.PI;
  return shape;
}

function addDashedVertical(slide, left, top, height, color, width = 2) {
  const dashHeight = 10;
  const gapHeight = 8;
  for (let offset = 0; offset < height; offset += dashHeight + gapHeight) {
    addRect(slide, left, top + offset, width, Math.min(dashHeight, height - offset), color);
  }
}

function addScatterChart(slide, position, data, xAxis, yAxis) {
  const chart = slide.charts.add("scatter", {
    position,
    series: [
      {
        name: "MAE-gated models",
        categories: data.labels,
        xValues: data.x,
        values: data.y,
        fill: C.blue,
        marker: { symbol: "circle", size: 9 },
      },
      {
        name: "MAE 10% gate",
        xValues: [data.gate, data.gate],
        values: [yAxis.min, yAxis.max],
        line: { style: "dashed", fill: C.orange, width: 2 },
        marker: { symbol: "none", size: 2 },
      },
    ],
    scatterOptions: { style: "marker" },
    hasLegend: false,
    xAxis,
    yAxis,
  });
  applyPresentationChartFont(chart, { fontFamily: font });
  return chart;
}

function processBox(slide, x, label, detail, color) {
  const box = slide.shapes.add({
    geometry: "roundRect",
    position: { left: x, top: 286, width: 230, height: 140 },
    fill: C.white,
    line: { style: "solid", fill: color, width: 2 },
    borderRadius: 8,
  });
  addText(slide, label, x + 18, 307, 194, 30, { fontSize: 21, bold: true, color });
  addText(slide, detail, x + 18, 348, 194, 55, { fontSize: 16, color: C.muted });
  return box;
}

function addConfigTable(slide) {
  const headers = ["模型", "net_irreps", "batch", "blocks", "相对 model baseline 的变化"];
  const values = [
    headers,
    ["model baseline", "64x0e+48x1e+16x2e\n+8x3e+8x4e+4x5e", "1", "3", "默认 v3 网络"],
    ["irreps-wide", "96x0e+72x1e+24x2e\n+12x3e+12x4e+6x5e", "1", "3", "各 angular channel 扩为 1.5×"],
    ["wide-batch-4", "同 irreps-wide", "4", "3", "只改 batch_size: 1 → 4"],
    ["wide-blocks-5", "同 irreps-wide", "1", "5", "只改 num_blocks: 3 → 5"],
  ];
  const table = slide.tables.add({
    rows: values.length,
    columns: headers.length,
    left: 62,
    top: 140,
    width: 1156,
    height: 312,
    columnWidths: [202, 384, 110, 110, 350],
    values,
  });
  table.borders.assign({ style: "solid", fill: C.rule, width: 1 });
  for (let col = 0; col < headers.length; col += 1) {
    const cell = table.getCell(0, col);
    cell.fill = C.ink;
    cell.text.style = { typeface: font, fontSize: 15, bold: true, color: C.white, autoFit: "shrinkText" };
  }
  for (let row = 1; row < values.length; row += 1) {
    for (let col = 0; col < headers.length; col += 1) {
      const cell = table.getCell(row, col);
      cell.fill = row % 2 ? C.white : C.grayFill;
      cell.text.style = { typeface: font, fontSize: col === 1 ? 13.5 : 14.5, color: C.ink, autoFit: "shrinkText" };
    }
  }
  return table;
}

function addResultTable(slide, rows, top, highlightRows) {
  const headers = ["Rank", "Model", "Val MAE", "SE_tan", "SE_rad", "SE_full", "SE_on", "SE_nn"];
  const values = [headers, ...rows.map(row => row.map(String))];
  const table = slide.tables.add({
    rows: values.length,
    columns: headers.length,
    left: 60,
    top,
    width: 1160,
    height: rows.length === 9 ? 398 : 258,
    columnWidths: [58, 240, 146, 146, 146, 146, 140, 138],
    values,
  });
  table.borders.assign({ style: "solid", fill: C.rule, width: 1 });
  for (let col = 0; col < headers.length; col += 1) {
    const cell = table.getCell(0, col);
    cell.fill = C.ink;
    cell.text.style = { typeface: font, fontSize: 15, bold: true, color: C.white, autoFit: "shrinkText" };
  }
  for (let row = 1; row < values.length; row += 1) {
    for (let col = 0; col < headers.length; col += 1) {
      const cell = table.getCell(row, col);
      cell.fill = row % 2 ? C.white : C.grayFill;
      cell.text.style = { typeface: font, fontSize: 14.5, color: C.ink, autoFit: "shrinkText" };
    }
  }
  for (const [rowIndexText, fill] of Object.entries(highlightRows)) {
    const rowIndex = Number(rowIndexText);
    for (let col = 0; col < headers.length; col += 1) {
      table.getCell(rowIndex, col).fill = fill;
      table.getCell(rowIndex, col).text.style = { typeface: font, fontSize: 14.5, bold: true, color: C.ink, autoFit: "shrinkText" };
    }
  }
  return table;
}

// 1. Cover
{
  const slide = presentation.slides.add();
  slide.background.fill = C.dark;
  addText(slide, "xDeepH 磁矩空间光滑性评估与参数探索", 84, 165, 750, 125, { fontSize: 43, bold: true, color: C.white });
  addText(slide, "CrI3 / NiBr2，MAE + Smoothness 双目标调参", 88, 322, 680, 44, { fontSize: 23, color: "#CBD5E1" });
  addRect(slide, 88, 395, 94, 5, C.orange);
  const orbit = slide.shapes.add({
    geometry: "ellipse",
    position: { left: 865, top: 150, width: 300, height: 300 },
    fill: "none",
    line: { style: "solid", fill: "#77C7BD", width: 4 },
  });
  const orbit2 = slide.shapes.add({
    geometry: "ellipse",
    position: { left: 900, top: 197, width: 230, height: 205 },
    fill: "none",
    line: { style: "solid", fill: "#517E9D", width: 2 },
  });
  orbit.rotation = -18;
  orbit2.rotation = 28;
  addRect(slide, 1007, 271, 28, 28, C.orange, "none", 14);
  addText(slide, "Progress sync", 88, 600, 300, 24, { fontSize: 15, color: "#94A3B8" });
  notes(slide, "Internal progress update. Data sources: finalized v3 smoothness reports for CrI3 and NiBr2.");
}

// 2. MAE motivation
{
  const slide = baseSlide("为什么不只看 MAE", 2);
  addText(slide, "同样拟合训练点，不代表磁矩空间中的局部响应同样平滑。", 76, 133, 1060, 40, { fontSize: 25, bold: true, color: C.ink });
  addText(slide, "相同训练观测", 112, 219, 160, 25, { fontSize: 17, bold: true, color: C.muted });
  addText(slide, "模型 A：局部响应平滑", 118, 294, 300, 28, { fontSize: 21, bold: true, color: C.blue });
  const smooth = [[155,435,125,-55],[280,380,125,4],[405,384,125,-48]];
  smooth.forEach(([x,y,w,h]) => addLine(slide, x, y, w, h, C.blue, 3));
  [[155,435],[280,380],[405,384],[530,336]].forEach(([x,y]) => addRect(slide, x - 7, y - 7, 15, 15, C.ink, "none", 8));
  addText(slide, "模型 B：训练点误差相近，但中间出现局部抖动", 694, 294, 460, 48, { fontSize: 21, bold: true, color: C.orange });
  const zigzag = [[725,435,31,-55],[756,380,31,48],[787,428,31,-48],[818,380,31,4],[849,384,31,-52],[880,332,31,56],[911,388,31,-52],[942,336,31,4],[973,340,31,-48],[1004,292,31,44],[1035,336,31,0]];
  zigzag.forEach(([x,y,w,h]) => addLine(slide, x, y, w, h, C.orange, 3));
  [[725,435],[849,384],[973,340],[1066,336]].forEach(([x,y]) => addRect(slide, x - 7, y - 7, 15, 15, C.ink, "none", 8));
  addRect(slide, 96, 535, 1080, 80, C.white, C.rule, 6);
  addText(slide, "Same MAE, different H(m) smoothness", 130, 551, 1020, 34, { fontSize: 25, bold: true, color: C.ink, alignment: "center" });
  notes(slide, "Schematic only. It demonstrates that pointwise training error can be similar while local magnetic-moment response differs.");
}

// 3. This round's workflow
{
  const slide = baseSlide("这轮我做了什么", 3);
  addText(slide, "用同精度筛选后，再比较磁矩方向响应的局部平滑性。", 76, 128, 1000, 32, { fontSize: 22, color: C.ink });
  const stages = [
    ["v3 短训", "统一 44k-step budget"],
    ["MAE 10% gate", "MAE ≤ 1.10 × best"],
    ["Magnetic rotation", "固定 validation 结构"],
    ["SE_tangent", "Taylor 残差评分"],
    ["因素比较", "basis / batch / blocks"],
  ];
  const boxes = stages.map(([label, detail], index) => {
    const x = 55 + index * 238;
    const color = index % 2 ? C.orange : C.blue;
    const box = slide.shapes.add({
      geometry: "roundRect",
      position: { left: x, top: 286, width: 194, height: 146 },
      fill: C.white,
      line: { style: "solid", fill: color, width: 2 },
      borderRadius: 8,
    });
    addText(slide, String(index + 1), x + 18, 306, 32, 28, { fontSize: 17, bold: true, color });
    addText(slide, label, x + 18, 342, 158, 30, { fontSize: 19, bold: true, color });
    addText(slide, detail, x + 18, 385, 158, 32, { fontSize: 15.5, color: C.muted });
    return box;
  });
  for (let i = 0; i < boxes.length - 1; i += 1) {
    slide.shapes.connect(boxes[i], boxes[i + 1], { kind: "straight", fromSide: "right", toSide: "left", line: { style: "solid", fill: C.muted, width: 2 }, head: { type: "arrow", width: "sm", length: "sm" } });
  }
  addText(slide, "SE_tangent 是材料内部主排名指标；SE_full 与 SE_radial 仅用于诊断。", 76, 530, 1060, 32, { fontSize: 19, color: C.blue, bold: true });
  addText(slide, "CrI3 与 NiBr2 采用不同 tangent 协议，不比较绝对 SE 大小。", 76, 584, 1060, 26, { fontSize: 17, color: C.muted });
  notes(slide, "Source: finalized v3 smoothness protocol. All ranking comparisons are material-internal; the MAE gate is MAE <= 1.10 x best MAE.");
}

// 4. Model configuration definitions
{
  const slide = baseSlide("模型配置定义", 4);
  addText(slide, "Backbone 系列逐项改变网络宽度、batch 或 blocks；basis 系列固定 wide-blocks-5 backbone。", 76, 112, 1080, 28, { fontSize: 18, color: C.muted });
  addConfigTable(slide);
  addRect(slide, 62, 485, 1156, 96, C.white, C.rule, 5);
  addText(slide, "Basis sweep", 86, 507, 160, 27, { fontSize: 19, bold: true, color: C.orange });
  addText(slide, "固定 wide-blocks-5，只改变 basis_type 与 basis_num。", 288, 507, 810, 27, { fontSize: 18, color: C.ink });
  addText(slide, "术语：model baseline = 默认网络；basis default = Gaussian 4C，编码为 basis_num=0。", 86, 548, 1050, 24, { fontSize: 17, bold: true, color: C.blue });
  notes(slide, "Source: /home/lws/workdir/xDeepH/CrI3/runs-v3/{baseline,irreps-wide,wide-batch-4,wide-blocks-5}/config.toml. The CrI3 basis runs inherit wide-blocks-5. basis_num=0 denotes the automatic Gaussian 4C basis default.");
}

// 5. Models in this analysis
{
  const slide = baseSlide("这轮纳入 SE 对比的模型", 5);
  addText(slide, "CrI3 主线：10 个完成短训 run；其中 9 个通过 MAE gate 并进入当前 SE 结果图。", 76, 115, 1060, 30, { fontSize: 19, bold: true, color: C.ink });
  const columns = [
    ["Backbone / optimization", "model baseline\nirreps-wide\nwide-batch-4\nwide-blocks-5", C.blue],
    ["Gaussian basis", "c2\nc3\nc4 (basis default)\nc6", C.blue],
    ["Bessel basis", "c2\nc3\nc4", C.orange],
  ];
  columns.forEach(([heading, content, color], index) => {
    const x = 76 + index * 382;
    addRect(slide, x, 182, 4, 300, color);
    addText(slide, heading, x + 24, 184, 300, 30, { fontSize: 21, bold: true, color });
    addText(slide, content, x + 24, 239, 300, 190, { fontSize: 22, color: C.ink, breakLine: false });
  });
  addRect(slide, 76, 510, 1084, 74, C.blueLight, "none", 5);
  addText(slide, "Gaussian 4C (basis default) = wide-blocks-5，同一个训练 run，不重复计数。", 100, 526, 1030, 26, { fontSize: 19, bold: true, color: C.blue });
  addText(slide, "NiBr2：结果页使用 wide-lr-2p5e-4 backbone 下的 Gaussian c2/c3 与 Bessel c2/c3/c4。失败、未完成和长训不进入当前 SE 图。", 76, 596, 1100, 44, { fontSize: 16, color: C.muted });
  notes(slide, "Source: CrI3 and NiBr2 runs-v3.csv plus finalized results.csv. CrI3 model baseline is completed but outside the 10% MAE gate; the current CrI3 SE result set therefore contains 9 models.");
}

// 6. Protocol
{
  const slide = baseSlide("Smoothness 测试协议", 6);
  addText(slide, "固定结构与边，只改变目标磁性原子的 magnetic moment。", 76, 130, 1030, 34, { fontSize: 21, color: C.ink });
  addText(slide, "H(s) ≈ H₀ + A₁s + A₂s² + A₃s³", 78, 188, 470, 35, { fontSize: 25, bold: true, color: C.ink });
  addText(slide, "SE = ||H − H_fit|| / ||H − H₀||", 76, 233, 470, 35, { fontSize: 25, bold: true, color: C.ink });
  addRect(slide, 70, 305, 490, 144, C.white, C.rule, 6);
  addText(slide, "tangent：保持 |m|，只转方向\nradial：保持方向，只改 |m|", 97, 333, 420, 66, { fontSize: 19, color: C.muted });
  addRect(slide, 72, 497, 488, 70, C.blueLight, "none", 5);
  addText(slide, "主排名：SE_tangent\n诊断：SE_full、SE_radial", 99, 511, 415, 43, { fontSize: 19, bold: true, color: C.blue });
  addText(slide, "Taylor residual 示意", 662, 179, 290, 25, { fontSize: 18, bold: true, color: C.muted });
  addLine(slide, 660, 480, 405, 0, C.ink, 2);
  addLine(slide, 660, 480, 0, -250, C.ink, 2);
  addText(slide, "s", 1076, 468, 22, 22, { fontSize: 17, bold: true, color: C.ink });
  addText(slide, "H", 638, 215, 22, 22, { fontSize: 17, bold: true, color: C.ink });
  [[700,438],[760,398],[820,360],[880,336],[940,338],[1000,368]].forEach(([x,y]) => addRect(slide, x, y, 13, 13, C.ink, "none", 7));
  addLine(slide, 706, 445, 54, -40, C.blue, 3);
  addLine(slide, 760, 405, 60, -42, C.blue, 3);
  addLine(slide, 820, 363, 60, -27, C.blue, 3);
  addLine(slide, 880, 336, 60, 4, C.blue, 3);
  addLine(slide, 940, 340, 60, 30, C.blue, 3);
  addLine(slide, 882, 336, 0, -48, C.orange, 2, "dashed");
  addText(slide, "cubic fit", 958, 312, 90, 20, { fontSize: 16, color: C.blue });
  addText(slide, "异常残差", 894, 270, 100, 20, { fontSize: 16, color: C.orange });
  addText(slide, "能由局部 Taylor 曲线解释 → SE 小\n局部抖动或异常残差 → SE 大", 660, 525, 440, 52, { fontSize: 19, bold: true, color: C.ink });
  notes(slide, "Source: smoothness-v3 input and scoring protocol. Taylor coordinate uses signed chord for tangent tests.");
}

// 7. Onsite circle
{
  const slide = baseSlide("Representative onsite trajectory under fixed-magnitude magnetic rotation", 7);
  const circle = await fs.readFile(circlePath);
  slide.images.add({
    blob: circle,
    contentType: "image/png",
    alt: "CrI3 representative onsite trajectory",
    fit: "contain",
    position: { left: 42, top: 112, width: 1190, height: 560 },
  });
  notes(slide, "Source: /share/lws/xDeepH/figures/smoothness-progress-2026-09-27/09_cri3_onsite_rotation_representative. Representative irreps-wide result: 32_6 / Cr(0) / orbital 11 / 73 angles. The pending three-model comparison will replace this figure after inference completes.");
}

// 8. CrI3 MAE-SE scatter
{
  const slide = baseSlide("CrI3：Validation MAE vs SE_tangent", 8);
  addText(slide, "Gaussian-c6 的 MAE 最低；wide-batch-4 的方向响应最平滑，Bessel-c4 紧随其后。", 76, 114, 1080, 30, { fontSize: 20, bold: true, color: C.ink });
  addText(slide, "左下角代表更低 MAE 与更低方向响应残差。", 76, 151, 700, 26, { fontSize: 17, color: C.muted });
  const position = { left: 105, top: 190, width: 780, height: 375 };
  addScatterChart(slide, position, cri3Scatter,
    { title: "Validation MAE (×10⁻⁵)", min: 8.1, max: 9.15, majorUnit: 0.2, textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: null },
    { title: "SE_tangent (×10⁻³)", min: 1.8, max: 4.2, majorUnit: 0.5, textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: { style: "solid", fill: C.rule, width: 1 } },
  );
  addDashedVertical(slide, 795, 198, 342, C.orange);
  addText(slide, "MAE 10% gate", 745, 175, 135, 22, { fontSize: 15, color: C.orange, bold: true });
  addText(slide, "Bessel-c4", 165, 505, 120, 22, { fontSize: 15, bold: true, color: C.orange });
  addText(slide, "wide-batch-4", 282, 483, 142, 22, { fontSize: 15, bold: true, color: C.blue });
  addText(slide, "Gaussian-c6", 124, 350, 132, 22, { fontSize: 15, bold: true, color: C.orange });
  addText(slide, "irreps-wide", 530, 390, 120, 22, { fontSize: 15, bold: true, color: C.muted });
  addRect(slide, 936, 212, 238, 214, C.white, C.rule, 6);
  addText(slide, "读图", 966, 239, 110, 28, { fontSize: 20, bold: true, color: C.ink });
  addText(slide, "MAE 最优与\ntangent smoothness 最优\n不重合。\n\nBessel-c4 位于更好的\n折中区域。", 966, 286, 175, 124, { fontSize: 17, color: C.muted });
  addText(slide, "完成 SE 的 9 个 CrI3 短训模型均通过 MAE gate。", 105, 612, 930, 28, { fontSize: 18, bold: true, color: C.blue });
  notes(slide, "Source: CrI3 final results.csv and smoothness-ranking.csv. X and Y are scaled only for display. Gate = 1.10 x 8.205951e-05 = 9.026546e-05.");
}

// 9. CrI3 basis trend
{
  const slide = baseSlide("CrI3：Basis 配置与方向 Smoothness", 9);
  addText(slide, "本轮主要扫描 basis_type × basisnum；basisnum 增大不保证更低 SE_tangent。", 76, 115, 900, 26, { fontSize: 18, color: C.muted });
  const chart = slide.charts.add("scatter", {
    position: { left: 95, top: 155, width: 730, height: 395 },
    series: [
      { name: "Gaussian", xValues: [2, 3, 4, 6], values: [3.860612, 2.680011, 3.283858, 2.998991], fill: C.blue, line: { style: "solid", fill: C.blue, width: 3 }, marker: { symbol: "circle", size: 9 }, valuesFormatCode: "0.000" },
      { name: "Bessel", xValues: [2, 3, 4], values: [2.504759, 2.471456, 2.135455], fill: C.orange, line: { style: "solid", fill: C.orange, width: 3 }, marker: { symbol: "diamond", size: 9 }, valuesFormatCode: "0.000" },
    ],
    scatterOptions: { style: "lineWithMarkers" },
    hasLegend: true,
    legend: { position: "top", textStyle: { typeface: font, fontSize: 15, fill: C.muted } },
    xAxis: { title: "basisnum / max channels", min: 1.7, max: 6.3, majorUnit: 1, numberFormatCode: "0\"C\"", textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: null },
    yAxis: { title: "SE_tangent (×10⁻³)", min: 1.8, max: 4.2, majorUnit: 0.5, textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: { style: "solid", fill: C.rule, width: 1 } },
  });
  applyPresentationChartFont(chart, { fontFamily: font });
  addText(slide, "Gaussian：c2 → c3 改善，c4（默认）上升，c6 部分回落。\nBessel：c2 → c3 → c4 总体改善。", 878, 207, 282, 82, { fontSize: 18, color: C.ink });
  addText(slide, "4C Gaussian = basis default\n(wide-blocks-5)", 510, 451, 210, 47, { fontSize: 14, bold: true, color: C.blue, alignment: "center" });
  addText(slide, "Gaussian-c6\nMAE = 8.21e-05", 878, 340, 250, 50, { fontSize: 18, bold: true, color: C.blue });
  addText(slide, "Bessel-c4\nMAE = 8.32e-05\n更好的 smoothness 折中点", 878, 438, 270, 72, { fontSize: 18, bold: true, color: C.orange });
  addText(slide, "结论：basisnum 越大不等于越 smooth。", 95, 614, 930, 32, { fontSize: 21, bold: true, color: C.blue });
  notes(slide, "Source: CrI3 final smoothness-ranking.csv and basis manifest. The 4C Gaussian point is wide-blocks-5, the default Gaussian-c4 configuration encoded as basis_num=0. Chart values are SE_tangent scaled by 10^-3.");
}

// 10. NiBr2 MAE-SE scatter
{
  const slide = baseSlide("NiBr2：Validation MAE vs SE_tangent", 10);
  addRect(slide, 60, 114, 1160, 58, C.blueLight, "none", 5);
  addText(slide, "Gaussian-c2 最平滑；Bessel-c4 的 MAE 更低，构成精度与 smoothness 的折中。", 83, 123, 1080, 25, { fontSize: 19, bold: true, color: C.ink });
  addText(slide, "冻结协议：5° / 10° / 20° 定模长旋转。5 个模型均为 8/8 reliable tangent points。", 83, 148, 1100, 20, { fontSize: 14.5, color: C.muted });
  const position = { left: 105, top: 200, width: 780, height: 365 };
  addScatterChart(slide, position, nibr2Scatter,
    { title: "Validation MAE (×10⁻⁵)", min: 5.25, max: 6.05, majorUnit: 0.2, textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: null },
    { title: "SE_tangent (×10⁻⁴)", min: 1.9, max: 3.1, majorUnit: 0.2, textStyle: { typeface: font, fontSize: 14, fill: C.muted }, majorGridlines: { style: "solid", fill: C.rule, width: 1 } },
  );
  addDashedVertical(slide, 748, 207, 334, C.orange);
  addText(slide, "MAE 10% gate", 696, 184, 135, 22, { fontSize: 15, color: C.orange, bold: true });
  addText(slide, "Bessel-c4", 350, 493, 120, 22, { fontSize: 15, bold: true, color: C.orange });
  addText(slide, "Gaussian-c2", 447, 515, 132, 22, { fontSize: 15, bold: true, color: C.blue });
  addRect(slide, 936, 243, 238, 196, C.white, C.rule, 6);
  addText(slide, "读图", 966, 271, 110, 28, { fontSize: 20, bold: true, color: C.ink });
  addText(slide, "Gaussian-c2 的\nSE_tangent 最低。\n\nBessel-c4 的 MAE 更低，\nSE 仅略高。", 966, 320, 180, 105, { fontSize: 17, color: C.muted });
  addText(slide, "NiBr2 的排名只在该固定角度协议内成立。", 105, 612, 930, 28, { fontSize: 18, bold: true, color: C.blue });
  notes(slide, "Source: /share/lws/xDeepH/NiBr2/evaluations-v3/magnetic-smoothness-tangent-v2-final/results.csv and smoothness-ranking.csv. Protocol: fixed 5/10/20 degree tangent rotations; all 5 models have 8/8 reliable points.");
}

// 11. Conclusions
{
  const slide = baseSlide("当前核心结论", 11);
  const conclusions = [
    ["1", "MAE 低不等于 H(m) 光滑。"],
    ["2", "同精度下，basis 会显著改变 tangent smoothness。"],
    ["3", "Bessel-c4 是当前最值得继续验证的跨材料候选。"],
  ];
  conclusions.forEach(([number, text], index) => {
    const y = 176 + index * 128;
    addRect(slide, 84, y, 42, 42, index === 2 ? C.orange : C.blue, "none", 21);
    addText(slide, number, 84, y + 6, 42, 28, { fontSize: 18, bold: true, color: C.white, alignment: "center" });
    addText(slide, text, 154, y + 3, 1010, 47, { fontSize: index === 2 ? 24 : 23, bold: true, color: index === 2 ? C.orange : C.ink });
    if (index < conclusions.length - 1) addRect(slide, 154, y + 64, 1000, 1, C.rule);
  });
  addText(slide, "材料之间采用不同 tangent 协议，因此只比较材料内部排名，不比较绝对 SE 大小。", 84, 621, 1060, 30, { fontSize: 16, color: C.muted });
  notes(slide, "Source: finalized CrI3 and NiBr2 smoothness reports. Cross-material conclusion is based on Bessel-c4 ranking second by SE_tangent in both materials.");
}

// 12. Next steps
{
  const slide = baseSlide("下一步：长训复核", 12);
  addText(slide, "长训完成后，保持当前材料内协议，单独复核 MAE 与 magnetic smoothness。", 76, 130, 1060, 36, { fontSize: 23, bold: true, color: C.ink });
  const nextSteps = [
    ["1", "读取完成的 shared checkpoint", "只使用实际完成的长训 checkpoint，不改变现有训练与队列。"],
    ["2", "复用当前材料内 smoothness 协议", "CrI3 保持现有小 tangent 窗口；NiBr2 保持 5° / 10° / 20°。"],
    ["3", "以独立长训组报告", "长训结果与 44k-step 短训分开展示，不直接混合排名。"],
  ];
  nextSteps.forEach(([number, title, detail], index) => {
    const y = 230 + index * 112;
    addRect(slide, 90, y, 46, 46, index === 2 ? C.orange : C.blue, "none", 23);
    addText(slide, number, 90, y + 7, 46, 28, { fontSize: 19, bold: true, color: C.white, alignment: "center" });
    addText(slide, title, 166, y + 1, 530, 32, { fontSize: 22, bold: true, color: C.ink });
    addText(slide, detail, 166, y + 42, 850, 28, { fontSize: 17, color: C.muted });
    if (index < nextSteps.length - 1) addRect(slide, 166, y + 83, 920, 1, C.rule);
  });
  notes(slide, "Planned follow-up only. Long-run results will be evaluated after a valid shared checkpoint is complete, using the existing material-specific smoothness protocol and reported separately from the 44k-step short-run group.");
}

const candidatePath = path.join(stagingDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const requirements = {
  explicitTotalSlideCount: 12,
  requiredNativeTableOwnerSlides: [4],
  requiredNativeChartOwnerSlides: [8, 9, 10],
  materializeLiteralChartWorkbooks: true,
  nativeChartTargetApplication: "powerpoint",
};
const expectedSlideSizeEmu = "12192000,6858000";
await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath: finalPptx,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", expectedSlideSizeEmu,
    "--validate-bullet-geometry",
    "--validate-heading-fit",
    "--require-native-table-slide", "4",
  ],
  requiredNativeTableOwnerSlides: [4],
  fontPolicy: { basis: "design", families: [font] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, "validation-visual-rebuild-v9.json"),
});

console.log(JSON.stringify({ finalPptx, font }, null, 2));
