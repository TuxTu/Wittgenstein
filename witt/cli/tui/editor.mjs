// The input: a text, a cursor and a history, changed by key events. It knows
// nothing of the terminal; `handle` says what the interface should do next.

import { TAB, cellWidth } from "./width.mjs";

export const SUBMIT = "submit", SWITCH = "switch", EXIT = "exit", INTERRUPT = "interrupt",
  REDRAW = "redraw", COMPLETE = "complete";

const INDENT = TAB.length;
const WORD = /[\p{L}\p{N}_]/u;

export class Editor {
  /** `history`: earlier inputs, oldest first (shared, appended to by `record`).
   *  `python`: Tab completes and Backspace removes a level of indentation. */
  constructor(history = [], python = true) {
    this.text = "";
    this.cursor = 0;                    // an index into `text`, never inside a character
    this.python = python;
    this.history = history;
    this.at = history.length;
    this.draft = "";                    // what was being typed before the history was browsed
  }

  set(text, cursor = text.length) {
    this.text = text;
    this.cursor = cursor;
  }

  insert(s) {
    this.text = this.text.slice(0, this.cursor) + s + this.text.slice(this.cursor);
    this.cursor += s.length;
  }

  remove(start, end) {
    start = Math.max(start, 0);
    end = Math.min(end, this.text.length);
    this.text = this.text.slice(0, start) + this.text.slice(end);
    this.cursor = start;
  }

  /** What was pasted, as typed: line breaks stay line breaks. */
  paste(text) {
    this.insert(text.replace(/\r\n?/g, "\n").replaceAll("\t", TAB).replace(/\n+$/, ""));
  }

  /** Another line, indented as the cursor's line (deeper after a colon). */
  newline() {
    const [start] = this.line();
    const line = this.text.slice(start, this.cursor);
    let indent = line.length - line.trimStart().length;
    if (this.python && line.trimEnd().endsWith(":")) indent += INDENT;
    this.insert("\n" + " ".repeat(this.python ? indent : 0));
  }

  /** Remember the text as submitted. */
  record() {
    const text = this.python ? this.text.replace(/\s+$/, "") : this.text;
    if (text.trim() && this.history[this.history.length - 1] !== text) this.history.push(text);
    this.at = this.history.length;
  }

  // -- positions ---------------------------------------------------------------------
  line() {
    const start = this.cursor > 0 ? this.text.lastIndexOf("\n", this.cursor - 1) + 1 : 0;
    const end = this.text.indexOf("\n", this.cursor);
    return [start, end < 0 ? this.text.length : end];
  }

  /** The start of the character before `i`: a whole code point, with the marks on it. */
  before(i) {
    while (i > 0) {
      i -= 1;
      const c = this.text.charCodeAt(i);
      if (c >= 0xdc00 && c <= 0xdfff && i > 0) i -= 1;
      const ch = String.fromCodePoint(this.text.codePointAt(i));
      if (ch === "\n" || cellWidth(ch) > 0) break;
    }
    return i;
  }

  after(i) {
    const n = this.text.length;
    if (i >= n) return n;
    i += this.text.codePointAt(i) > 0xffff ? 2 : 1;
    while (i < n) {
      const ch = String.fromCodePoint(this.text.codePointAt(i));
      if (ch === "\n" || cellWidth(ch) > 0) break;
      i += ch.length;
    }
    return i;
  }

  wordLeft() {
    let i = this.cursor;
    while (i > 0 && !WORD.test(this.text[i - 1])) i -= 1;
    while (i > 0 && WORD.test(this.text[i - 1])) i -= 1;
    return i;
  }

  wordRight() {
    let i = this.cursor;
    const n = this.text.length;
    while (i < n && !WORD.test(this.text[i])) i += 1;
    while (i < n && WORD.test(this.text[i])) i += 1;
    return i;
  }

  // -- history -----------------------------------------------------------------------
  recall(step) {
    const at = this.at + step;
    if (at < 0 || at > this.history.length) return;
    if (this.at === this.history.length) this.draft = this.text;
    this.at = at;
    this.set(at === this.history.length ? this.draft : this.history[at]);
  }

  /** Move a line up or down inside a text of several lines. False at the first
   *  or the last line, where the arrow browses the history instead. */
  vertical(step) {
    const [start, end] = this.line();
    if ((step < 0 && start === 0) || (step > 0 && end === this.text.length)) return false;
    const column = this.cursor - start;
    if (step < 0) {
      const above = start > 1 ? this.text.lastIndexOf("\n", start - 2) + 1 : 0;
      this.cursor = Math.min(above + column, start - 1);
    } else {
      let below = this.text.indexOf("\n", end + 1);
      if (below < 0) below = this.text.length;
      this.cursor = Math.min(end + 1 + column, below);
    }
    const c = this.text.charCodeAt(this.cursor);
    if (c >= 0xdc00 && c <= 0xdfff) this.cursor -= 1;       // not inside a character
    return true;
  }

  // -- keys --------------------------------------------------------------------------
  /** `str` and `key` as Node's `keypress` event gives them. */
  handle(str, key = {}) {
    const name = key.name, ctrl = !!key.ctrl, meta = !!key.meta;
    const [start, end] = this.line();
    if (name === "return" && !meta && !key.shift) {
      if (!this.python && this.text[this.cursor - 1] === "\\") {     // backslash, Enter: a line break
        this.remove(this.cursor - 1, this.cursor);
        this.newline();
        return null;
      }
      return SUBMIT;
    }
    if (name === "return" || name === "enter" || (ctrl && name === "j")) this.newline();
    else if (name === "escape") return SWITCH;
    else if (name === "tab" && key.shift) return SWITCH;
    else if (ctrl && name === "c") return INTERRUPT;
    else if (ctrl && name === "d") {
      if (!this.text) return EXIT;
      this.remove(this.cursor, this.after(this.cursor));
    } else if (ctrl && name === "l") return REDRAW;
    else if (name === "backspace" && (meta || ctrl)) this.remove(this.wordLeft(), this.cursor);
    else if (name === "backspace") {
      const before = this.text.slice(start, this.cursor);
      if (this.python && before && !before.trim())                   // in the indentation: one level
        this.remove(this.cursor - ((before.length - 1) % INDENT + 1), this.cursor);
      else if (this.cursor) this.remove(this.before(this.cursor), this.cursor);
    } else if (name === "delete") this.remove(this.cursor, this.after(this.cursor));
    else if (name === "tab") {
      if (this.text.startsWith("/") && !this.text.includes(" ")) return COMPLETE;
      if (this.python && this.text.slice(start, this.cursor).trim()) return COMPLETE;
      this.insert(TAB);
    } else if ((name === "left" && (ctrl || meta)) || (meta && name === "b")) this.cursor = this.wordLeft();
    else if ((name === "right" && (ctrl || meta)) || (meta && name === "f")) this.cursor = this.wordRight();
    else if (name === "left" || (ctrl && name === "b")) this.cursor = this.before(this.cursor);
    else if (name === "right" || (ctrl && name === "f")) this.cursor = this.after(this.cursor);
    else if (name === "home" || (ctrl && name === "a")) this.cursor = start;
    else if (name === "end" || (ctrl && name === "e")) this.cursor = end;
    else if (ctrl && name === "k") this.remove(this.cursor, end);
    else if (ctrl && name === "u") this.remove(start, this.cursor);
    else if (ctrl && name === "w") this.remove(this.wordLeft(), this.cursor);
    else if (meta && name === "d") this.remove(this.cursor, this.wordRight());
    else if (name === "up" || (ctrl && name === "p")) {
      if (!this.vertical(-1)) this.recall(-1);
    } else if (name === "down" || (ctrl && name === "n")) {
      if (!this.vertical(+1)) this.recall(+1);
    } else if (str && !ctrl && !meta && str >= " " && str !== "\x7f" && !/^\x1b/.test(str))
      this.insert(str);
    return null;
  }
}

/** The longest text every one of `items` starts with. */
export function commonPrefix(items) {
  if (!items.length) return "";
  let prefix = items[0];
  for (const item of items) {
    let i = 0;
    while (i < prefix.length && i < item.length && prefix[i] === item[i]) i += 1;
    prefix = prefix.slice(0, i);
  }
  return prefix;
}
