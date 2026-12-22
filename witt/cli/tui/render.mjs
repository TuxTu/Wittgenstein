// What is drawn. The transcript is ordinary output, kept and scrolled by the
// terminal; below it a small live region (output still on its line, the
// spinner, the input box, the hints) is redrawn in place.

import { cellWidth, clean, fit, textWidth, wrap } from "./width.mjs";

const ESC = "\x1b[";

/** Colours and glyphs; `colour: false` (NO_COLOR) draws without attributes. */
export function theme({ colour = true, legacy = false } = {}) {
  const sgr = (code) => (colour ? (s) => (s ? `${ESC}${code}m${s}${ESC}0m` : s) : (s) => s);
  return {
    dim: sgr("2"), bold: sgr("1"), error: sgr("38;5;203"),
    command: sgr("38;5;75"), instruct: sgr("38;5;215"), chat: sgr("38;5;114"), accent: sgr("38;5;141"),
    border: sgr("38;5;244"),
    gutter: legacy ? "└" : "⎿",
    frames: legacy ? ["|", "/", "-", "\\"] : ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"],
    mark: "◆",
  };
}

/** The rows of the input and where the cursor is in them. Each line of `text`
 *  starts with a label (`first` for the first, `more` after it) and wraps. */
export function layoutInput(first, more, text, cursor, width) {
  width = Math.max(width, 4);
  const rows = [], labels = [];
  let at = [0, 0], offset = 0;
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    let row = i ? more : first, used = textWidth(row), index = offset;
    labels[rows.length] = row;
    const here = cursor >= offset && cursor <= offset + line.length;
    for (const ch of line) {
      const w = cellWidth(ch);
      if (used + w > width) {
        rows.push(row);
        row = "";
        used = 0;
      }
      if (here && index === cursor) at = [rows.length, used];
      const shown = ch === "\t" ? " " : ch < " " ? String.fromCodePoint(0x2400 + ch.codePointAt(0)) : ch;
      row += shown;
      used += shown === ch ? w : 1;
      index += ch.length;
    }
    if (here && index === cursor) {
      if (used >= width) {                  // after a full row: the start of the next
        rows.push(row);
        row = "";
        used = 0;
      }
      at = [rows.length, used];
    }
    rows.push(row);
    offset += line.length + 1;
  }
  return { rows, at, labels };
}

/** A window of at most `room` rows that holds the cursor's row. */
export function windowed({ rows, at, labels }, room) {
  room = Math.max(room, 1);
  if (rows.length <= room) return { rows, at, labels };
  const top = Math.min(Math.max(0, at[0] - room + 1), rows.length - room);
  return { rows: rows.slice(top, top + room), at: [at[0] - top, at[1]],
           labels: Array.from({ length: room }, (_, i) => labels[top + i]) };
}

/** Names set out in columns, in at most `limit` rows. */
export function columns(items, width, limit) {
  if (!items.length || limit <= 0) return [];
  const cell = Math.min(Math.max(...items.map(textWidth)) + 2, width);
  const per = Math.max(Math.floor(width / cell), 1);
  const rows = [];
  for (let i = 0; i < items.length && rows.length < limit; i += per)
    rows.push(items.slice(i, i + per).map((s) => fit(s, cell - 1).padEnd(cell)).join("").trimEnd());
  const shown = rows.length * per;
  if (shown < items.length) rows[rows.length - 1] = fit(rows[rows.length - 1], width - 12) + ` … +${items.length - shown + per}`;
  return rows;
}

function pad(text, width) {
  return text + " ".repeat(Math.max(width - textWidth(text), 0));
}

/** The input box: rounded, as wide as `width`, the label coloured by `paint`. */
export function box(t, paint, rows, width, labels = []) {
  const inner = width - 4;
  const edge = (s) => t.border(s);
  const out = [edge("╭" + "─".repeat(width - 2) + "╮")];
  rows.forEach((row, i) => {
    const label = labels[i] || "";
    const body = label ? paint(label) + pad(row.slice(label.length), inner - label.length) : pad(row, inner);
    out.push(edge("│") + " " + body + " " + edge("│"));
  });
  out.push(edge("╰" + "─".repeat(width - 2) + "╯"));
  return out;
}

/** Output text as transcript rows: wrapped, behind a gutter on the first row. */
export function outputRows(t, lines, width, first, paint = (s) => s) {
  const out = [];
  for (const line of lines) {
    for (const row of wrap(clean(line), Math.max(width - 4, 2))) {
      out.push((first ? "  " + t.dim(t.gutter) + " " : "    ") + paint(row));
      first = false;
    }
  }
  return out;
}

/** The live region and the transcript above it, on one terminal. */
export class Live {
  constructor(write, size) {
    this.write = write;
    this.size = size;                   // () => [columns, rows]
    this.rows = [];                     // as last drawn (plain widths in `widths`)
    this.widths = [];
    this.above = 0;                     // terminal rows between the region's top and the cursor
    this.width = 0;
    this.queue = [];                    // transcript rows waiting to be written
    this.cursorShown = true;
    this.cursorRow = 0;                 // where the cursor was left, in the region
    this.cursorColumn = 0;
  }

  /** Rows of transcript, written above the live region at the next `draw`. */
  print(rows) {
    for (const row of rows) this.queue.push(row);
  }

  /** Draw: the waiting transcript rows, then `rows` (each `{text, width}`) as
   *  the live region, with the cursor at `at` ([row, column]) or hidden. */
  draw(rows, at = null) {
    const [width] = this.size();
    let above = this.above;
    const resized = this.width && width !== this.width;
    if (resized) {
      // The terminal re-wrapped what was drawn: count the rows it takes now.
      above = 0;
      for (let i = 0; i < this.cursorRow; i += 1) above += Math.max(Math.ceil(this.widths[i] / width), 1);
      above += Math.floor(this.cursorColumn / width);
    }
    let out = "\x1b[?2026h" + (above ? `${ESC}${above}A` : "") + "\r";
    if (resized) out += `${ESC}J`;
    // A row that already reads as it should is passed over, not written again.
    const kept = !resized && !this.queue.length ? this.rows : [];
    for (const row of this.queue) out += row + `${ESC}K\r\n`;
    this.queue = [];
    out += rows.map((r, i) => (kept[i] && kept[i].text === r.text ? "" : r.text + `${ESC}K`)).join("\r\n");
    if (rows.length < kept.length || !kept.length) out += `${ESC}J`;
    const last = rows.length - 1;
    const target = Math.max(at ? at[0] : last, 0);
    if (last > target) out += `${ESC}${last - target}A`;
    out += "\r" + (at && at[1] ? `${ESC}${at[1]}C` : "");
    if (!!at !== this.cursorShown) {
      out += at ? `${ESC}?25h` : `${ESC}?25l`;
      this.cursorShown = !!at;
    }
    out += "\x1b[?2026l";
    this.rows = rows;
    this.widths = rows.map((r) => r.width);
    this.cursorRow = target;
    this.cursorColumn = at ? at[1] : 0;
    this.above = target;
    this.width = width;
    this.write(out);
  }

  /** Leave the region as it is and continue below it. */
  finish() {
    const down = this.rows.length - 1 - this.above;
    this.write((down > 0 ? `${ESC}${down}B` : "") + "\r\n" + (this.cursorShown ? "" : `${ESC}?25h`));
    this.cursorShown = true;
    this.rows = [];
    this.widths = [];
    this.above = 0;
    this.width = 0;
  }

  /** Forget the region (the screen was cleared). */
  reset() {
    this.rows = [];
    this.widths = [];
    this.above = 0;
    this.width = 0;
  }
}

export const row = (text, width = null) => ({ text, width: width === null ? textWidth(text) : width });
