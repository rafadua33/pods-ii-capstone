// Builds one report section's Word file from its markdown source.
//
// Usage: node build_report.js <section.md> <output.docx> [--figures <dir>] [--equation-placeholders]
//   Figures are read from <dir>, by default the "figures" folder next to the markdown file.
//   --equation-placeholders writes each equation as a highlighted line holding its LaTeX, for
//   editors (such as WPS) that draw Word equations badly: paste the LaTeX into the editor's
//   equation tool, then delete the line.
//
// The markdown is a deliberately small subset, so that every section looks the same:
//   "# Title"                          section title (the footer shows the text before ":")
//   "## Heading"                       D/Y/F/A headings
//   plain lines                        justified paragraphs; **bold** and *italic* inside
//   "<!-- widths: a,b,... -->"         column widths in twentieths of a point, summing to 9360,
//                                      on the line before every pipe table
//   "| a | b |" lines                  a table (the first row is the header)
//   "*Table N: ...*"                   a table caption
//   "![file.png|pxW|pxH](caption)"     a figure at the full 6.5 in text width
//   "![file.png|pxW|pxH|in](caption)"  a figure printed "in" inches wide (at most 6.5)
//   "@@NAME@@"                         a display equation defined in EQUATIONS below
// Anything else, including bullet lists, fails loudly: the report is prose only.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  HeadingLevel, AlignmentType, WidthType, ShadingType, BorderStyle, Footer, PageNumber,
  // Imported as OMath so it does not shadow the global Math used for figure sizes.
  Math: OMath, MathRun, MathSum,
} = require("docx");
// fflate ships with docx; used to patch equation fonts after packing (see fixMathFonts).
const { unzipSync, zipSync, strFromU8, strToU8 } = require("fflate");

const args = process.argv.slice(2);
const figFlag = args.indexOf("--figures");
const FIG = figFlag >= 0 ? args.splice(figFlag, 2)[1] : null;
const phFlag = args.indexOf("--equation-placeholders");
const EQUATION_PLACEHOLDERS = phFlag >= 0;
if (EQUATION_PLACEHOLDERS) args.splice(phFlag, 1);
const [SRC, OUT] = args;
if (!SRC || !OUT || (figFlag >= 0 && !FIG)) {
  throw new Error("usage: node build_report.js <section.md> <output.docx> [--figures <dir>] [--equation-placeholders]");
}
const FIG_DIR = FIG || path.join(path.dirname(path.resolve(SRC)), "figures");
if (!fs.existsSync(FIG_DIR)) throw new Error(`figures folder not found: ${FIG_DIR} (pass --figures <dir>)`);
const FONT = "Arial";
const TEXT_W = 9360; // 6.5 in of text width on US Letter with 1 in margins

// Display equations, referenced from the markdown as "@@NAME@@" on a line of their own.
// Built as native Word equations (OMML) so they can be edited in Word, not as images; each also
// carries its LaTeX, used instead with --equation-placeholders. Keep the two in step.
const EQUATIONS = {
  // Q5: the expected cost of action a over the four types.
  // To add one, give it a name here and write "@@NAME@@" on its own line in the markdown.
  EQ_EXPECTED_COST: {
    latex: String.raw`E(a) = \sum_{t} P(t)\, c(t,a)`,
    omml: () => new OMath({ children: [
      new MathRun("E(a) = "),
      new MathSum({ children: [new MathRun("P(t) c(t, a)")], subScript: [new MathRun("t")] }),
    ] }),
  },
};

// Bold and italic runs from "**x**" and "*x*".
function runs(text, base = {}) {
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).filter(Boolean).map((t) => {
    if (t.startsWith("**")) return new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base });
    if (t.startsWith("*")) return new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base });
    return new TextRun({ text: t, font: FONT, ...base });
  });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
function table(lines, widths) {
  const total = widths.reduce((a, c) => a + c, 0);
  if (total !== TEXT_W) throw new Error(`table widths sum to ${total}, expected ${TEXT_W}`);
  const rows = lines.filter((l) => !/^\|\s*-/.test(l)).map((l) => l.slice(1, -1).split("|").map((c) => c.trim()));
  rows.forEach((r) => { if (r.length !== widths.length) throw new Error(`row has ${r.length} cells, expected ${widths.length}: ${r}`); });
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((cells, r) => new TableRow({
      tableHeader: r === 0,
      cantSplit: true,
      children: cells.map((c, i) => new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        borders: { top: border, bottom: border, left: border, right: border },
        shading: r === 0 ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 50, bottom: 50, left: 80, right: 80 },
        children: [new Paragraph({ children: runs(c, { size: 17, bold: r === 0 || undefined }) })],
      })),
    })),
  });
}

function figure(spec, caption) {
  // Optional 4th field: printed width in inches (default: the full 6.5 in text width),
  // so a figure can be shrunk without changing its aspect ratio.
  const [file, w, h, inches] = spec.split("|");
  const width = inches ? Math.round(Number(inches) * 96) : 624; // pixels at 96 dpi
  if (!(width > 0 && width <= 624)) throw new Error(`figure width must be within 6.5 in: ${spec}`);
  const file_path = path.join(FIG_DIR, file);
  if (!fs.existsSync(file_path)) throw new Error(`figure not found: ${file_path}`);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file_path),
        transformation: { width, height: Math.round(width * Number(h) / Number(w)) },
        altText: { title: file, description: caption, name: file } })] }),
    new Paragraph({ children: runs(caption, { italics: true, size: 19, color: "404040" }), spacing: { after: 240 } }),
  ];
}

const out = [];
const lines = fs.readFileSync(SRC, "utf8").split("\n");
const titleLine = lines.find((l) => l.startsWith("# "));
if (!titleLine) throw new Error("the markdown needs a '# ' title line");
const TITLE = titleLine.slice(2).replace(/\*/g, "").trim();
const FOOTER_LABEL = TITLE.split(":")[0].trim(); // "Question 5: ..." -> "Question 5"
let widths = null;
for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  if (!line.trim()) continue;
  if (line.startsWith("# ")) {
    out.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(line.slice(2)) }));
  } else if (line.startsWith("## ")) {
    out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(line.slice(3)) }));
  } else if (line.startsWith("<!-- widths:")) {
    widths = line.replace(/<!-- widths:|-->/g, "").split(",").map((x) => Number(x.trim()));
  } else if (line.startsWith("|")) {
    const block = [];
    while (i < lines.length && lines[i].startsWith("|")) block.push(lines[i++]);
    i--;
    if (!widths) throw new Error("table without a widths comment");
    out.push(table(block, widths));
    widths = null;
  } else if (line.startsWith("![")) {
    const m = line.match(/^!\[([^\]]+)\]\((.+)\)$/);
    if (!m) throw new Error(`bad figure line: ${line}`);
    out.push(...figure(m[1], m[2]));
  } else if (line.startsWith("*Table")) {
    out.push(new Paragraph({ children: runs(line.slice(1, -1), { italics: true, size: 19, color: "404040" }), spacing: { before: 80, after: 240 } }));
  } else if (line.startsWith("@@")) {
    const name = line.trim().slice(2, -2);
    if (!EQUATIONS[name]) throw new Error(`unknown equation: ${line}`);
    const eq = EQUATIONS[name];
    const body = EQUATION_PLACEHOLDERS
      ? new TextRun({ text: `[Equation here. LaTeX: ${eq.latex}]`, font: FONT, highlight: "yellow" })
      : eq.omml();
    out.push(new Paragraph({ children: [body], alignment: AlignmentType.CENTER, spacing: { before: 60, after: 160 } }));
  } else if (/^[-*] /.test(line)) {
    throw new Error(`bullet found; the report is prose only: ${line}`);
  } else {
    out.push(new Paragraph({ children: runs(line), spacing: { after: 160, line: 288 }, alignment: AlignmentType.JUSTIFIED }));
  }
}

const doc = new Document({
  creator: "PODS II capstone team",
  title: TITLE,
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 34, bold: true }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 300, after: 140 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [`${FOOTER_LABEL} · page `, PageNumber.CURRENT], font: FONT, size: 18, color: "7F7F7F" })] })] }) },
    children: out,
  }],
});
// Math runs without a font inherit the document's Arial, which has no math-italic letters, so Word
// draws them as garbage. Word itself writes Cambria Math on every math run; do the same.
function fixMathFonts(buf) {
  const files = unzipSync(new Uint8Array(buf));
  const name = "word/document.xml";
  const xml = strFromU8(files[name]);
  const font = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>';
  // w:rPr must follow m:rPr (if any) and precede m:t inside each m:r.
  const fixed = xml.replace(/(<m:r>(?:<m:rPr>.*?<\/m:rPr>)?)(<m:t[ >])/g, `$1${font}$2`);
  const runs = (xml.match(/<m:r>/g) || []).length;
  const patched = (fixed.match(/Cambria Math/g) || []).length / 2;
  if (patched !== runs) throw new Error(`patched ${patched} of ${runs} math runs`);
  files[name] = strToU8(fixed);
  // Keep [Content_Types].xml first, as Word writes it; some readers expect that order.
  const ordered = { "[Content_Types].xml": files["[Content_Types].xml"] };
  for (const [k, v] of Object.entries(files)) if (!(k in ordered)) ordered[k] = v;
  return Buffer.from(zipSync(ordered));
}

Packer.toBuffer(doc).then((buf) => {
  const out = fixMathFonts(buf);
  fs.writeFileSync(OUT, out);
  console.log("wrote", OUT, out.length, "bytes");
});
