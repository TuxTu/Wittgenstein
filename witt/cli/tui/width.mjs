// Text measured in terminal cells, not characters: a CJK character or an emoji
// takes two cells and a combining mark none. The same rules as witt/cli/width.py.

export const TAB = "    ";

// East Asian Wide and Fullwidth, without the emoji (those are matched by property).
const WIDE = [
  [0x1100, 0x115f], [0x2329, 0x232a], [0x2e80, 0x303e], [0x3041, 0x33ff], [0x3400, 0x4dbf],
  [0x4e00, 0x9fff], [0xa000, 0xa4cf], [0xa960, 0xa97f], [0xac00, 0xd7a3], [0xf900, 0xfaff],
  [0xfe10, 0xfe19], [0xfe30, 0xfe6f], [0xff00, 0xff60], [0xffe0, 0xffe6], [0x16fe0, 0x16fe4],
  [0x17000, 0x18cff], [0x1aff0, 0x1b2ff], [0x1f200, 0x1f251], [0x20000, 0x3fffd],
];
const ZERO = /[\p{Mn}\p{Me}\p{Cf}]/u;
const EMOJI = /\p{Emoji_Presentation}/u;
const ASCII = /^[\x20-\x7e]*$/;
const SEQUENCE = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()*+][0-B]|\x1b[@-Z\\-_]/g;

const cache = new Map();

/** Cells one character (a code point) takes: 0, 1 or 2. */
export function cellWidth(ch) {
  const o = ch.codePointAt(0);
  if (o >= 0x20 && o < 0x7f) return 1;
  if (o < 0x20 || (o >= 0x7f && o < 0xa0)) return 0;
  let w = cache.get(o);
  if (w === undefined) {
    if (ZERO.test(ch)) w = 0;
    else if (o >= 0x1100 && (WIDE.some(([a, b]) => o >= a && o <= b) || EMOJI.test(ch))) w = 2;
    else w = 1;
    if (cache.size < 8192) cache.set(o, w);
  }
  return w;
}

export function textWidth(text) {
  if (ASCII.test(text)) return text.length;
  let n = 0;
  for (const ch of text) n += cellWidth(ch);
  return n;
}

/** `text` as it can be put on a row: no escape sequences, tabs as spaces, other
 *  control characters as their pictures. */
export function clean(text) {
  if (ASCII.test(text)) return text;
  text = text.replace(SEQUENCE, "").replaceAll("\t", TAB);
  let out = "";
  for (const ch of text) {
    const o = ch.codePointAt(0);
    out += o < 0x20 ? String.fromCodePoint(0x2400 + o) : o === 0x7f ? "␡"
      : o >= 0x80 && o <= 0x9f ? "�" : ch;
  }
  return out;
}

/** `text` cut into rows of at most `width` cells (at least one row). A two-cell
 *  character that does not fit moves whole to the next row. */
export function wrap(text, width) {
  width = Math.max(width, 2);
  if (ASCII.test(text)) {
    if (text.length <= width) return [text];
    const rows = [];
    for (let i = 0; i < text.length; i += width) rows.push(text.slice(i, i + width));
    return rows;
  }
  const rows = [];
  let row = "", used = 0;
  for (const ch of text) {
    const w = cellWidth(ch);
    if (used + w > width) {
      rows.push(row);
      row = "";
      used = 0;
    }
    row += ch;
    used += w;
  }
  rows.push(row);
  return rows;
}

/** `text` cut to at most `width` cells, with an ellipsis if something was cut. */
export function fit(text, width) {
  if (textWidth(text) <= width) return text;
  let out = "", used = 0;
  for (const ch of text) {
    const w = cellWidth(ch);
    if (used + w > width - 1) break;
    out += ch;
    used += w;
  }
  return out + "…";
}
