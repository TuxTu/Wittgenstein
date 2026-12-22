// The parts of the Node.js interface that need no terminal and no model.
import assert from "node:assert/strict";
import { test } from "node:test";

import { App, COMMAND } from "../../witt/cli/tui/app.mjs";
import { COMPLETE, EXIT, Editor, INTERRUPT, SUBMIT, SWITCH, commonPrefix } from "../../witt/cli/tui/editor.mjs";
import { Live, columns, layoutInput, row, windowed } from "../../witt/cli/tui/render.mjs";
import { clean, fit, textWidth, wrap } from "../../witt/cli/tui/width.mjs";

const key = (name, more = {}) => [undefined, { name, ...more }];
const type = (editor, text) => {
  for (const ch of text) editor.handle(ch, { name: ch, sequence: ch });
};

test("width is counted in cells", () => {
  assert.equal(textWidth("abc"), 3);
  assert.equal(textWidth("你好"), 4);
  assert.equal(textWidth("e\u0301"), 1);               // a combining accent takes none
  assert.equal(textWidth("😀"), 2);
  assert.equal(textWidth("a\u200db"), 2);              // a joiner takes none
  assert.deepEqual(wrap("abcdef", 4), ["abcd", "ef"]);
  assert.deepEqual(wrap("a你好b", 3), ["a你", "好b"]);  // a wide character moves whole
  assert.deepEqual(wrap("", 5), [""]);
  assert.equal(fit("abcdefgh", 5), "abcd…");
  assert.equal(textWidth(fit("你好你好", 5)), 5);
});

test("text is cleaned before it is put on a row", () => {
  assert.equal(clean("\x1b[31mred\x1b[0m"), "red");
  assert.equal(clean("a\tb"), "a    b");
  assert.equal(clean("a\x07b"), "a\u2407b");
  assert.equal(clean("a\x9bb"), "a\ufffdb");           // C1: a terminal would read CSI
});

test("editing a line", () => {
  const e = new Editor([], true);
  type(e, "hello world");
  e.handle(...key("left", { ctrl: true }));
  assert.equal(e.cursor, 6);
  e.handle(...key("w", { ctrl: true }));
  assert.equal(e.text, "world");
  e.handle(...key("end"));
  e.handle(...key("backspace"));
  assert.equal(e.text, "worl");
  e.handle(...key("a", { ctrl: true }));
  e.handle(...key("k", { ctrl: true }));
  assert.equal(e.text, "");
  assert.equal(e.handle(...key("d", { ctrl: true })), EXIT);
  assert.equal(e.handle(...key("escape")), SWITCH);
  assert.equal(e.handle(...key("tab", { shift: true })), SWITCH);
  assert.equal(e.handle(...key("c", { ctrl: true })), INTERRUPT);
  assert.equal(e.handle(...key("return")), SUBMIT);
});

test("the cursor moves by whole characters", () => {
  const e = new Editor([], false);
  type(e, "a😀e\u0301");
  e.handle(...key("left"));
  assert.equal(e.text.slice(e.cursor), "e\u0301");     // the accent goes with its letter
  e.handle(...key("left"));
  assert.equal(e.text.slice(e.cursor), "😀e\u0301");   // never between two surrogates
  e.handle(...key("backspace"));
  assert.equal(e.text, "😀e\u0301");
  e.handle(...key("delete"));
  assert.equal(e.text, "e\u0301");
});

test("lines, indentation and Tab", () => {
  const e = new Editor([], true);
  type(e, "for i in x:");
  e.newline();
  assert.equal(e.text, "for i in x:\n    ");           // deeper after a colon
  type(e, "pass");
  e.newline();
  assert.equal(e.text, "for i in x:\n    pass\n    ");
  e.handle(...key("backspace"));                        // in the indentation: one level
  assert.equal(e.text, "for i in x:\n    pass\n");
  assert.equal(e.handle(...key("tab")), null);          // at the start of a line: indent
  assert.equal(e.text, "for i in x:\n    pass\n    ");
  type(e, "p.re");
  assert.equal(e.handle(...key("tab")), COMPLETE);
  e.handle(...key("up"));
  e.handle(...key("up"));
  assert.equal(e.text.slice(0, e.cursor), "for i in");   // the column is kept, within the line
  const prompt = new Editor([], false);
  type(prompt, "one\\");
  assert.equal(prompt.handle(...key("return")), null);  // backslash, Enter: a line break
  assert.equal(prompt.text, "one\n");
  prompt.paste("two\r\nthree\n");
  assert.equal(prompt.text, "one\ntwo\nthree");
});

test("history keeps the line being typed", () => {
  const history = ["first", "second"];
  const e = new Editor(history, true);
  type(e, "draft");
  e.handle(...key("up"));
  assert.equal(e.text, "second");
  e.handle(...key("up"));
  e.handle(...key("up"));
  assert.equal(e.text, "first");
  e.handle(...key("down"));
  e.handle(...key("down"));
  assert.equal(e.text, "draft");
  e.set("x = 1\n    ");
  e.record();
  assert.deepEqual(history, ["first", "second", "x = 1"]);
  e.record();
  assert.equal(history.length, 3);                      // not twice in a row
  assert.equal(commonPrefix(["resid_mid", "resid_post", "resid_pre"]), "resid_");
});

test("the input wraps and the cursor follows", () => {
  let l = layoutInput(">>> ", "... ", "abcdefgh", 8, 8);
  assert.deepEqual(l.rows, [">>> abcd", "efgh"]);
  assert.deepEqual(l.at, [1, 4]);
  l = layoutInput(">>> ", "... ", "abcd", 4, 8);        // after a full row: the next one
  assert.deepEqual(l.rows, [">>> abcd", ""]);
  assert.deepEqual(l.at, [1, 0]);
  l = layoutInput(">>> ", "... ", "a\nb你", 2, 8);
  assert.deepEqual(l.rows, [">>> a", "... b你"]);
  assert.deepEqual(l.at, [1, 4]);
  assert.deepEqual([l.labels[0], l.labels[1]], [">>> ", "... "]);
  const tall = layoutInput("> ", "  ", Array.from({ length: 10 }, (_, i) => `l${i}`).join("\n"), 4, 20);
  const w = windowed(tall, 3);
  assert.equal(w.rows.length, 3);
  assert.equal(w.rows[w.at[0]], "  l1");                // the cursor's row is in the window
  assert.deepEqual(columns(["aa", "bb", "cc"], 9, 4), ["aa  bb", "cc"]);
});

// A terminal that understands just what the live region writes.
class Term {
  constructor(cols = 40) {
    this.cols = cols;
    this.lines = [""];
    this.r = 0;
    this.c = 0;
  }
  write(data) {
    const re = /\x1b\[(\??[0-9;]*)([A-Za-z])|\r|\n|[^\x1b\r\n]+/gu;
    for (const m of data.matchAll(re)) {
      if (m[0] === "\r") this.c = 0;
      else if (m[0] === "\n") {
        this.r += 1;
        if (this.r === this.lines.length) this.lines.push("");
      } else if (m[2]) {
        const n = parseInt(m[1], 10) || 1;
        if (m[2] === "A") this.r = Math.max(this.r - n, 0);
        else if (m[2] === "B") this.r += n;
        else if (m[2] === "C") this.c += n;
        else if (m[2] === "K") this.lines[this.r] = this.lines[this.r].slice(0, this.c);
        else if (m[2] === "J") {
          this.lines[this.r] = this.lines[this.r].slice(0, this.c);
          this.lines.length = this.r + 1;
        }
      } else {
        const line = this.lines[this.r].padEnd(this.c);
        this.lines[this.r] = line.slice(0, this.c) + m[0] + line.slice(this.c + m[0].length);
        this.c += m[0].length;
      }
    }
  }
}

test("the live region is redrawn in place under the transcript", () => {
  const term = new Term();
  const live = new Live((s) => term.write(s), () => [term.cols, 24]);
  live.draw([row("box 1"), row("status")], [0, 3]);
  assert.deepEqual(term.lines, ["box 1", "status"]);
  assert.deepEqual([term.r, term.c], [0, 3]);
  live.print(["out 1", "out 2"]);
  live.draw([row("spin")], null);
  assert.deepEqual(term.lines, ["out 1", "out 2", "spin"]);
  live.print(["out 3"]);
  live.draw([row("box 2"), row("more"), row("status")], [1, 2]);
  assert.deepEqual(term.lines, ["out 1", "out 2", "out 3", "box 2", "more", "status"]);
  assert.deepEqual([term.r, term.c], [4, 2]);
  live.draw([], [0, 0]);                                 // closed: only the transcript stays
  assert.deepEqual(term.lines, ["out 1", "out 2", "out 3", ""]);
});

// The app against a session that is played by the test.
function app(reply) {
  const term = new Term(60);
  const sent = [];
  const closed = [];
  const a = new App({
    terminal: { write: (s) => term.write(s), size: () => [term.cols, 24] },
    backend: { send: (r) => { sent.push(r); if (reply) reply(r, a); }, interrupt: () => sent.push({ op: "interrupt" }) },
    history: { COMMAND: [], INSTRUCT: [], CHAT: [] }, colour: false, model: "tiny", onClose: (c) => closed.push(c),
  });
  a.onEvent({ t: "ready", name: "tiny", layers: 2, hidden: 8, engine: "E", device: "cpu" });
  const keys = (text) => a.onKeys([...text].map((ch) => ch === "\r" ? key("return") : ch === "\x1b" ? key("escape")
    : ch === "\t" ? key("tab") : ch === "\x03" ? key("c", { ctrl: true }) : [ch, { name: ch, sequence: ch }]));
  return { a, term, sent, closed, keys };
}

test("a command is sent, echoed when it starts, and its output follows", () => {
  const { a, term, sent, keys } = app();
  keys("1 + 1");
  keys("\r");
  assert.deepEqual(sent[0], { op: "run", mode: "command", text: "1 + 1", width: 55, id: 1 });
  a.onEvent({ t: "start", id: 1 });
  a.onEvent({ t: "out", s: "2\npart", err: false });
  a.render();
  assert.ok(term.lines.includes(">>> 1 + 1") && term.lines.includes("  ⎿ 2"));
  assert.equal(term.lines.at(-2), "    part");           // unfinished: still in the live region
  keys("x");                                             // typing waits for the command
  a.onEvent({ t: "out", s: "\rdone\n", err: false });    // a carriage return restarts the line
  a.onEvent({ t: "done", id: 1, quit: false, prompts: 0 });
  a.render();
  assert.ok(term.lines.includes("    done") && !term.lines.includes("    part"));
  assert.ok(term.lines.at(-1).startsWith("  COMMAND"));
});

test("an unfinished block gets another line, and Ctrl+C clears, then leaves", () => {
  const { a, term, sent, closed, keys } = app((r, a) => {
    if (r.op === "run" && r.text === "if x:") a.onEvent({ t: "more", id: r.id });
  });
  keys("if x:");
  keys("\r");
  assert.equal(a.editor.text, "if x:\n    ");
  a.render();
  assert.ok(term.lines.some((l) => l.startsWith("│ ...")));
  keys("\x03");
  assert.equal(a.editor.text, "");
  keys("\x03");
  assert.deepEqual(closed, []);
  keys("\x03");
  assert.deepEqual(closed, [0]);
  assert.equal(sent.filter((r) => r.op === "run").length, 1);
});

test("messages of one conversation, and an answer that arrives without line breaks", () => {
  const { a, term, sent, keys } = app();
  keys("\x1b\x1b");
  assert.equal(a.mode, "chat");
  a.render();
  assert.ok(term.lines.some((l) => l.startsWith("│ chat> a message: the model answers")));
  keys("Hello\r");
  assert.deepEqual(sent[0], { op: "run", mode: "chat", text: "Hello", width: 55, new: true, id: 1 });
  a.onEvent({ t: "start", id: 1 });
  const words = Array.from({ length: 30 }, (_, i) => `word${i}`).join(" ");
  for (let i = 0; i < words.length; i += 7) a.onEvent({ t: "out", s: words.slice(i, i + 7), err: false });
  a.render();
  const live = term.lines.filter((l) => l.includes("word"));
  assert.ok(live.length > 2 && live.at(-1).endsWith("word29"), "all of it can be read before the line ends");
  a.onEvent({ t: "out", s: "\n", err: false });
  a.onEvent({ t: "done", id: 1, quit: false, prompts: 1 });
  a.render();
  assert.equal(term.lines.filter((l) => l.includes("word")).map((l) => l.slice(4)).join(""), words);
  keys("And?\r");
  assert.equal(sent[1].new, false);                      // the same conversation
  a.onEvent({ t: "start", id: 2 });
  a.onEvent({ t: "done", id: 2, quit: false, prompts: 1 });
  keys("\x1b\x1b\x1b");                                 // once around: another one
  assert.equal(a.mode, "chat");
  keys("Hi\r");
  assert.equal(sent[2].new, true);
});

test("modes, prompts, completion and commands", () => {
  const { a, term, sent, keys } = app();
  keys("\x1b");
  assert.equal(a.mode, "instruct");
  keys("Hello there\r");
  assert.equal(sent[0].mode, "instruct");
  a.onEvent({ t: "start", id: 1 });
  a.onEvent({ t: "tokens", rows: ["Hello there", "·    ·"], count: 2 });
  a.onEvent({ t: "done", id: 1, quit: false, prompts: 1, stored: 0 });
  a.render();
  for (const line of ["> Hello there", "  ⎿ Hello there", "    ·    ·", "    prompts[0] · 2 tokens"])
    assert.ok(term.lines.includes(line), line);
  assert.ok(term.lines.at(-1).endsWith("1 prompt"));
  keys("\x1b");
  assert.equal(a.mode, "chat");
  keys("\x1b");
  assert.equal(a.mode, COMMAND);
  keys("p.res\t");
  assert.deepEqual(sent[1], { op: "complete", text: "p.res", id: 2 });
  keys("x");                                             // typed before the answer: kept, in order
  a.onEvent({ t: "completions", id: 2, start: 3, items: ["resid_mid", "resid_post"] });
  assert.equal(a.editor.text, "p.resid_x");
  keys("\x03/pr\t");
  assert.equal(a.editor.text, "/prompts");
  keys("\r");
  assert.deepEqual(sent[2], { op: "list", what: "prompts", id: 3 });
  a.onEvent({ t: "start", id: 3 });
  a.onEvent({ t: "done", id: 3, quit: false, prompts: 1 });
  keys("/help\r");
  a.render();
  assert.ok(term.lines.some((l) => l.includes("Esc, Shift+Tab")));
  assert.equal(sent.length, 3);                          // /help is answered here
});

test("keys pasted without brackets keep their line breaks", () => {
  const { a } = app();
  a.onKeys([["a", { name: "a" }], key("return"), ["b", { name: "b" }], key("return"), ["c", { name: "c" }]]);
  assert.equal(a.editor.text, "a\nb\nc");
  a.onKeys([key("paste-start"), ["x", { name: "x" }], key("return"), ["y", { name: "y" }], key("paste-end")]);
  assert.equal(a.editor.text, "a\nb\ncx\ny");
});
