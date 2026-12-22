// The interface: three modes over one session, as in the Python REPL.
//
//   >>>    COMMAND    Python, in a namespace with the model and the stored prompts
//   >      INSTRUCT   a text, stored as a prompt and shown token by token
//   chat>  CHAT       a message, answered by the model; the conversation is stored too
//
// ESC goes from one to the next. The session lives in another process (backend.mjs);
// this file turns keys into requests and events into rows.

import { COMPLETE, EXIT, Editor, INTERRUPT, REDRAW, SUBMIT, SWITCH, commonPrefix } from "./editor.mjs";
import { Live, box, columns, layoutInput, outputRows, row, theme, windowed } from "./render.mjs";
import { clean, fit, textWidth, wrap } from "./width.mjs";

export const COMMAND = "command", INSTRUCT = "instruct", CHAT = "chat";
const NEXT = { [COMMAND]: INSTRUCT, [INSTRUCT]: CHAT, [CHAT]: COMMAND };
const NAME = { [COMMAND]: "COMMAND", [INSTRUCT]: "INSTRUCT", [CHAT]: "CHAT" };
const LABEL = { [COMMAND]: [">>> ", "... "], [INSTRUCT]: ["> ", "  "], [CHAT]: ["chat> ", "      "] };
const PLACEHOLDER = {
  [COMMAND]: "p = prompts[-1];  p[-1][3].resid_post.norm()",
  [INSTRUCT]: "a prompt, stored and shown token by token",
  [CHAT]: "a message: the model answers",
};

export const COMMANDS = [
  ["/help", "keys and commands"],
  ["/prompts", "the stored prompts"],
  ["/vars", "your variables"],
  ["/struct", "the model's structure"],
  ["/mode", "the next mode: COMMAND, INSTRUCT, CHAT"],
  ["/clear", "clear the screen"],
  ["/exit", "leave"],
];

const HELP = `\
Modes
  >>>  COMMAND    Python, with the model as m and the stored prompts as prompts
  >    INSTRUCT   a text: stored as a prompt and shown token by token
  chat> CHAT      a message, answered by the model; the conversation is one of
                  prompts, and ends when the mode is left

Keys
  Esc, Shift+Tab     the next mode
  Enter              run the command / store the prompt / send the message
  Alt+Enter, Ctrl+J  a line break (a Python block continues by itself)
  Tab                complete a name: p[-1][3].res<Tab>
  Up, Down           history
  Ctrl+C             interrupt a running command; clear the input; twice: leave
  Ctrl+D             leave

Commands
${COMMANDS.map(([name, what]) => `  ${name.padEnd(10)} ${what}`).join("\n")}

In COMMAND mode
  p = prompts[-1]                  the last stored prompt
  h = p[-1][3].resid_post          a value, used as a torch tensor
  p[-1][3].resid_post += v         an in-place operation edits the prompt
  generate(p, 16)                  its text and 16 more tokens, with its edits
  inspect(p), last(), struct, help`;

export class App {
  /** `terminal`: {write, size}. `backend`: {send, interrupt, stop}. `history`:
   *  {COMMAND: [], INSTRUCT: [], CHAT: []}. `onClose(code)` is called once, at the end. */
  constructor({ terminal, backend, history, mode = COMMAND, colour = true, legacy = false,
                model = "", onClose = () => {} }) {
    this.terminal = terminal;
    this.backend = backend;
    this.t = theme({ colour, legacy });
    this.live = new Live(terminal.write, terminal.size);
    this.history = history;
    this.editors = {
      [COMMAND]: new Editor(history.COMMAND, true),
      [INSTRUCT]: new Editor(history.INSTRUCT, false),
      [CHAT]: new Editor(history.CHAT, false),
    };
    this.mode = mode;
    this.fresh = true;                  // the next message starts a conversation
    this.phase = "loading";             // loading, idle, waiting, running, asking, closed
    this.model = model;
    this.info = null;
    this.prompts = 0;
    this.partial = { raw: "", err: false };
    this.first = true;                  // the next output row opens an exchange
    this.pending = null;                // {id, echo}: sent, not yet started
    this.nextId = 1;
    this.held = [];                     // keys typed while waiting for the session
    this.hints = [];
    this.notice = "";
    this.armed = 0;                     // when Ctrl+C was last pressed on an empty input
    this.pasting = null;
    this.ask = null;                    // the editor of a line the command reads
    this.tokens = 0;
    this.started = Date.now();
    this.frame = 0;
    this.timer = setInterval(() => this.tick(), 100);
    this.timer.unref?.();
    this.onClose = onClose;
    this.render();
  }

  get editor() {
    return this.ask || this.editors[this.mode];
  }

  get width() {
    return Math.max(this.terminal.size()[0] - 1, 20);       // the last column is never written
  }

  paint(mode = this.mode) {
    return this.t[mode];
  }

  next() {
    this.mode = NEXT[this.mode];
    this.fresh = true;
  }

  // -- drawing -----------------------------------------------------------------------
  tick() {
    if (this.phase === "loading" || this.phase === "running") {
      this.frame += 1;
      this.render();
    }
  }

  /** Draw once, after everything that has already arrived is handled. */
  schedule() {
    if (this.scheduled) return;
    this.scheduled = true;
    setImmediate(() => {
      this.scheduled = false;
      this.render();
    });
  }

  render() {
    if (this.phase === "closed") return;
    const t = this.t, width = this.width, height = this.terminal.size()[1];
    const rows = [];
    let at = null;
    const partial = this.shown();
    if (partial)                         // its last rows: all of it goes to the transcript when it ends
      for (const line of wrap(clean(partial), width - 4).slice(-Math.max(height - 4, 1)))
        rows.push(row("    " + (this.partial.err ? t.error : (s) => s)(line), textWidth(line) + 4));
    if (this.phase === "loading" || this.phase === "running") {
      const seconds = Math.floor((Date.now() - this.started) / 1000);
      const what = this.phase === "loading" ? `Loading ${this.model}…` : "Running…";
      const more = (seconds >= 1 ? ` ${seconds}s` : "") + "  ctrl+c to " +
        (this.phase === "loading" ? "leave" : "interrupt");
      const text = fit(`${t.frames[this.frame % t.frames.length]} ${what}`, width);
      const rest = width - textWidth(text) >= 8 ? fit(more, width - textWidth(text)) : "";
      rows.push(row(t.accent(text) + t.dim(rest), textWidth(text + rest)));
    } else {
      const asking = this.phase === "asking";
      const [first, more] = asking ? ["? ", "  "] : LABEL[this.mode];
      const editor = this.editor;
      const paint = asking ? t.accent : this.paint();
      const room = Math.max(height - 8 - rows.length, 1);
      const hints = this.hintRows(width, Math.min(6, Math.max(height - 6, 1)));
      const shown = windowed(layoutInput(first, more, editor.text, editor.cursor, width - 4), room);
      let boxed = box(t, paint, shown.rows, width, shown.labels);
      if (!editor.text && !asking) {     // an empty input says what it is for
        const hint = fit(PLACEHOLDER[this.mode], width - 4 - first.length);
        boxed[1] = t.border("│") + " " + paint(first) + t.dim(hint) +
          " ".repeat(width - 4 - first.length - textWidth(hint)) + " " + t.border("│");
      }
      rows.push(...boxed.map((text) => row(text, width)));
      at = [rows.length - boxed.length + 1 + shown.at[0], 2 + shown.at[1]];
      rows.push(...hints);
    }
    this.live.draw(rows, at);
  }

  /** What stands below the box: candidates, the command menu, a notice, or the status. */
  hintRows(width, limit) {
    const t = this.t, text = this.editor.text;
    if (this.phase === "asking") {
      const what = fit("the command reads a line · ctrl+c: end of input", width - 2);
      return [row("  " + t.dim(what), textWidth(what) + 2)];
    }
    if (this.notice) return [row("  " + t.dim(fit(this.notice, width - 2)), Math.min(textWidth(this.notice), width - 2) + 2)];
    if (this.hints.length) return this.hints.slice(0, limit).map((h) => row("  " + t.dim(h), textWidth(h) + 2));
    if (text.startsWith("/") && !/\s/.test(text)) {
      const menu = COMMANDS.filter(([name]) => name.startsWith(text)).slice(0, limit);
      if (menu.length)
        return menu.map(([name, what]) => {
          const line = fit(`${name.padEnd(10)} ${what}`, width - 2);
          return row("  " + this.paint()(line.slice(0, name.length)) + t.dim(line.slice(name.length)), textWidth(line) + 2);
        });
    }
    const left = NAME[this.mode];
    const right = `${this.prompts} prompt${this.prompts === 1 ? "" : "s"}`;
    let middle = " · esc to switch · tab to complete · /help";
    if (left.length + middle.length + right.length + 4 > width) middle = " · /help";
    if (left.length + middle.length + right.length + 4 > width) middle = "";
    const gap = Math.max(width - 2 - left.length - middle.length - right.length, 1);
    const line = "  " + this.paint()(left) + t.dim(middle) + " ".repeat(gap) + t.dim(right);
    return [row(line, Math.min(2 + left.length + middle.length + gap + right.length, width))];
  }

  // -- the transcript ----------------------------------------------------------------
  header() {
    const t = this.t, i = this.info, width = this.width;
    const title = `${t.mark} witt  ${this.model || i.name}`;
    const facts = `  ${i.layers} layers · d=${i.hidden} · ${i.engine} · ${i.device}`;
    const inner = Math.min(Math.max(textWidth(title), textWidth(facts)) + 2, width - 4);
    const line = (s, paint) => {
      const cut = fit(s, inner);
      return t.border("│") + " " + paint(cut) + " ".repeat(inner - textWidth(cut)) + " " + t.border("│");
    };
    this.live.print([
      t.border("╭" + "─".repeat(inner + 2) + "╮"),
      line(title, t.bold), line(facts, t.dim),
      t.border("╰" + "─".repeat(inner + 2) + "╯"),
      "  " + t.dim(fit("esc: COMMAND (>>>), INSTRUCT (>), CHAT (chat>) · /help for more", width - 2)),
      "",
    ]);
  }

  echo(first, more, text, paint) {
    const rows = [];
    text.split("\n").forEach((line, i) => {
      const label = i ? more : first;
      wrap(clean(line), Math.max(this.width - label.length, 2)).forEach((part, k) =>
        rows.push((k ? " ".repeat(label.length) : paint(label)) + part));
    });
    return rows;
  }

  output(lines, err = false) {
    this.live.print(outputRows(this.t, lines, this.width, this.first, err ? this.t.error : (s) => s));
    this.first = false;
  }

  /** The unfinished line as it reads now: what follows its last carriage return. */
  shown() {
    const raw = this.partial.raw.replace(/\r$/, "");
    return raw.slice(raw.lastIndexOf("\r") + 1);
  }

  flushPartial() {
    const text = this.shown();
    this.partial.raw = "";
    if (text) this.output([text], this.partial.err);
  }

  feed(text, err) {
    if (!text) return;
    if (this.partial.err !== err) this.flushPartial();
    this.partial.err = err;
    const parts = (this.partial.raw + text).split("\n");
    this.partial.raw = parts.pop();
    const cut = this.partial.raw.lastIndexOf("\r", this.partial.raw.length - 2);
    if (cut >= 0) this.partial.raw = this.partial.raw.slice(cut + 1);
    if (parts.length)
      this.output(parts.map((p) => {
        p = p.replace(/\r$/, "");
        return p.slice(p.lastIndexOf("\r") + 1);
      }), err);
  }

  // -- events from the session ---------------------------------------------------------
  onEvent(event) {
    if (this.phase === "closed") return;
    switch (event.t) {
      case "ready":
        this.info = event;
        this.flushPartial();
        this.header();
        this.idle();
        break;
      case "fatal":
        this.flushPartial();
        this.live.print(["", this.t.error(fit(`witt could not start: ${event.error}`, this.width)), ""]);
        this.close(1);
        return;
      case "out":
        this.feed(event.s, !!event.err);
        break;
      case "more":
        if (this.pending && event.id === this.pending.id) {
          this.pending = null;
          this.editor.newline();
          this.idle();
        }
        break;
      case "start":
        if (this.pending && event.id === this.pending.id) {
          this.live.print(this.pending.echo);
          this.editor.record();
          this.editor.set("");
          this.phase = "running";
          this.started = Date.now();
          this.first = true;
          this.tokens = 0;
        }
        break;
      case "tokens": {
        this.flushPartial();
        const t = this.t;
        this.live.print(event.rows.map((r, i) =>
          (this.first && i === 0 ? "  " + t.dim(t.gutter) + " " : "    ") + (i % 2 ? t.dim(r) : r)));
        this.first = false;
        this.tokens = event.count;
        break;
      }
      case "input":
        this.flushPartial();
        this.ask = new Editor([], false);
        this.phase = "asking";
        break;
      case "completions":
        if (this.pending && event.id === this.pending.id) {
          this.pending = null;
          const typed = this.editor.text.slice(this.editor.cursor - event.start, this.editor.cursor);
          const common = commonPrefix(event.items);
          if (common.length > typed.length) this.editor.insert(common.slice(typed.length));
          this.hints = event.items.length > 1 ? columns(event.items, this.width - 2, 4) : [];
          this.idle(false);
        }
        break;
      case "done":
        if (this.phase !== "running" && this.phase !== "asking") break;
        this.flushPartial();
        if (event.stored !== undefined && event.stored !== null)
          this.live.print(["    " + this.t.dim(`prompts[${event.stored}] · ${this.tokens} token${this.tokens === 1 ? "" : "s"}`)]);
        this.live.print([""]);
        this.prompts = event.prompts ?? this.prompts;
        this.ask = null;
        if (event.quit) {
          this.close(0);
          return;
        }
        this.idle();
        break;
      default:
        break;
    }
    this.schedule();
  }

  /** Output that did not come through the protocol (a library, a child process). */
  onStray(text) {
    if (this.phase === "closed") return;
    this.feed(text, false);
    this.schedule();
  }

  onExit(code, error) {
    if (this.phase === "closed") return;
    this.flushPartial();
    this.live.print(["", this.t.error(error ? `The session could not run: ${error.message}`
      : `The session ended (exit status ${code}).`), ""]);
    this.close(code || 1);
  }

  /** Back at the input; the keys typed meanwhile are handled now. */
  idle(clear = true) {
    this.phase = "idle";
    if (clear) this.hints = [];
    const held = this.held;
    this.held = [];
    for (const [str, key] of held) {
      if (this.phase === "idle" || this.phase === "asking") this.key(str, key);
      else this.held.push([str, key]);
    }
  }

  // -- keys --------------------------------------------------------------------------
  /** The keys of one read. Several at once with line breaks among them were
   *  pasted (by a terminal without bracketed paste): only the last Enter submits. */
  onKeys(batch) {
    batch.forEach(([str, key], i) => {
      const pasted = batch.length > 2 && i < batch.length - 1 && key && key.name === "return" && !this.pasting;
      this.key(str, key || {}, pasted);
    });
    this.render();
  }

  key(str, key, pasted = false) {
    if (this.phase === "closed") return;
    const ctrlC = key.ctrl && key.name === "c";
    if (key.name === "paste-start") {
      this.pasting = "";
      return;
    }
    if (key.name === "paste-end") {
      const text = this.pasting || "";
      this.pasting = null;
      if (this.phase === "idle" || this.phase === "asking") {
        this.editor.paste(text);
        this.hints = [];
      }
      return;
    }
    if (this.pasting !== null) {
      this.pasting += key.name === "return" || key.name === "enter" ? "\n" : key.name === "tab" ? "\t"
        : str && str >= " " ? str : "";
      return;
    }
    if (this.phase === "loading") {
      if (ctrlC) this.close(130);
      return;
    }
    if (this.phase === "running") {
      if (ctrlC) this.backend.interrupt();
      return;
    }
    if (this.phase === "waiting") {
      this.held.push([str, key]);
      return;
    }
    if (this.phase === "asking") return this.answer(str, key);
    this.notice = "";
    if (pasted) {
      this.editor.insert("\n");
      return;
    }
    const editor = this.editor;
    const action = editor.handle(str, key);
    if (action !== COMPLETE) this.hints = [];
    if (action === SUBMIT) this.submit();
    else if (action === SWITCH) this.next();
    else if (action === EXIT) this.close(0);
    else if (action === REDRAW) this.clear();
    else if (action === COMPLETE) this.complete();
    else if (action === INTERRUPT) {
      if (editor.text) editor.set("");
      else if (Date.now() - this.armed < 2000) this.close(0);
      else {
        this.armed = Date.now();
        this.notice = "Press Ctrl+C again to leave";
      }
    }
  }

  /** A line for the command that reads one (`input()`, a debugger). */
  answer(str, key) {
    const editor = this.ask;
    const end = (key.ctrl && key.name === "c") || (key.ctrl && key.name === "d" && !editor.text);
    if (end || (key.name === "return" && !key.meta)) {
      this.output([this.shownAsk(end ? "" : editor.text)]);
      this.backend.send({ op: "input", text: end ? null : editor.text });
      this.ask = null;
      this.phase = "running";
    } else if (key.name !== "escape" && key.name !== "tab") editor.handle(str, key);
  }

  shownAsk(text) {
    return "? " + text;
  }

  send(request, echo) {
    const id = this.nextId++;
    this.pending = { id, echo };
    this.phase = "waiting";
    this.backend.send({ ...request, id });
  }

  submit() {
    const editor = this.editor, text = editor.text, mode = this.mode;
    const [first, more] = LABEL[mode];
    if (!text.trim()) {
      editor.set("");
      return;
    }
    const word = text.trim();
    const slash = COMMANDS.some(([name]) => name === word);
    if (slash || (mode === COMMAND && word.startsWith("/"))) return this.slash(word);
    const echo = this.echo(first, more, mode === COMMAND ? text.replace(/\s+$/, "") : text, this.paint());
    const request = { op: "run", mode, text, width: this.width - 4 };
    if (mode === CHAT) {
      request.new = this.fresh;
      this.fresh = false;
    }
    this.send(request, echo);
  }

  slash(word) {
    const editor = this.editor, echo = [this.paint()(word)];
    const local = (rows) => {
      this.live.print([...echo, ...rows, ""]);
      editor.record();
      editor.set("");
    };
    if (word === "/help") local(outputRows(this.t, HELP.split("\n"), this.width, true));
    else if (word === "/mode") {
      editor.set("");
      this.next();
    } else if (word === "/clear") {
      editor.set("");
      this.clear();
    } else if (word === "/exit") this.close(0);
    else if (word === "/prompts" || word === "/vars") this.send({ op: "list", what: word.slice(1) }, echo);
    else if (word === "/struct") this.send({ op: "run", mode: COMMAND, text: "struct", force: true, width: this.width - 4 }, echo);
    else local(outputRows(this.t, [`No command ${word}: /help lists them.`], this.width, true, this.t.error));
  }

  complete() {
    const editor = this.editor, text = editor.text;
    if (text.startsWith("/")) {
      const names = COMMANDS.map(([name]) => name).filter((name) => name.startsWith(text));
      const common = commonPrefix(names);
      if (common.length > text.length) editor.set(common);
      return;
    }
    this.send({ op: "complete", text: text.slice(0, editor.cursor) }, []);
  }

  clear() {
    this.terminal.write("\x1b[2J\x1b[H");
    this.live.reset();
    if (this.info) this.header();
  }

  /** Leave: the transcript stays, the live region goes. */
  close(code) {
    if (this.phase === "closed") return;
    this.flushPartial();
    this.live.draw([], [0, 0]);
    this.phase = "closed";
    clearInterval(this.timer);
    this.onClose(code);
  }
}
