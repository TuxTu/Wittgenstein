#!/usr/bin/env node
// witt, in the terminal:  node main.mjs [model] [--python PYTHON] [--engine E]
// [--device D] [--trust-remote-code] [--instruct | --chat]. Started by
// `witt --tui`, or directly. It needs Node.js 18 or later and nothing else; the
// session is a Python process.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";

import { App, CHAT, COMMAND, INSTRUCT } from "./app.mjs";
import { Backend } from "./backend.mjs";

const DEFAULT_MODEL = "Qwen/Qwen3-0.6B";
const USAGE = `usage: witt-tui [model] [--python PYTHON] [--engine torch|sglang|vllm] [--device DEVICE]
                [--trust-remote-code] [--instruct | --chat]

Inspect and edit the hidden states of a language model, interactively.

  model        a Hugging Face model id or a checkpoint directory
               (asked for if omitted; default ${DEFAULT_MODEL})
  --python     the Python that has witt installed (default: $WITT_PYTHON,
               else python3, on Windows python); may hold arguments: "py -3.12"
  --engine     torch (default), sglang or vllm
  --device     cuda, mps, cpu or auto (torch engine)
  --trust-remote-code
               run the Python code a checkpoint brings along for its model
  --instruct   start in INSTRUCT mode
  --chat       start in CHAT mode`;

function parse(argv) {
  const options = { model: "", python: process.env.WITT_PYTHON || (process.platform === "win32" ? "python" : "python3"),
                    engine: "torch", device: "", trust: false, mode: COMMAND };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const value = () => {
      if (arg.includes("=")) return arg.slice(arg.indexOf("=") + 1);
      i += 1;
      if (i >= argv.length) throw new Error(`${arg} needs a value`);
      return argv[i];
    };
    const flag = arg.split("=")[0];
    if (flag === "-h" || flag === "--help") {
      console.log(USAGE);
      process.exit(0);
    } else if (flag === "--python") options.python = value();
    else if (flag === "--engine") options.engine = value();
    else if (flag === "--device") options.device = value();
    else if (flag === "--trust-remote-code") options.trust = true;
    else if (flag === "--instruct") options.mode = INSTRUCT;
    else if (flag === "--chat") options.mode = CHAT;
    else if (arg.startsWith("-")) throw new Error(`unknown option ${arg}`);
    else if (!options.model) options.model = arg;
    else throw new Error(`one model, not also ${arg}`);
  }
  return options;
}

// -- history, shared with the Python REPL ------------------------------------------------
function historyPath() {
  const set = process.env.WITT_HISTORY;
  return set === undefined ? path.join(os.homedir(), ".witt_history") : set;
}

function loadHistory() {
  const history = { COMMAND: [], INSTRUCT: [], CHAT: [] };
  try {
    const saved = JSON.parse(fs.readFileSync(historyPath(), "utf8"));
    for (const mode of Object.keys(history))
      if (Array.isArray(saved[mode])) history[mode] = saved[mode].filter((h) => typeof h === "string");
  } catch {
    // none yet
  }
  return history;
}

function saveHistory(history, keep = 1000) {
  const file = historyPath();
  if (!file) return;
  try {
    fs.writeFileSync(file, JSON.stringify(Object.fromEntries(
      Object.entries(history).map(([mode, lines]) => [mode, lines.slice(-keep)]))));
  } catch {
    // not worth failing for
  }
}

async function main() {
  let options;
  try {
    options = parse(process.argv.slice(2));
  } catch (error) {
    console.error(`witt-tui: ${error.message}\n\n${USAGE}`);
    return 2;
  }
  const { stdin, stdout } = process;
  if (!stdin.isTTY || !stdout.isTTY) {
    console.error("witt-tui needs a terminal; without one, use: python -m witt --plain");
    return 2;
  }
  // Before anything else reads the keyboard: a lone ESC is a key after 50 ms.
  readline.emitKeypressEvents(stdin, { escapeCodeTimeout: 50 });
  if (!options.model) {
    const ask = readline.createInterface({ input: stdin, output: stdout });
    const answer = await new Promise((resolve) => {
      ask.on("close", () => resolve(null));
      ask.question(`Enter Model ID (default: ${DEFAULT_MODEL}): `, resolve);
    });
    ask.close();
    if (answer === null) return 130;
    options.model = answer.trim() || DEFAULT_MODEL;
  }

  const history = loadHistory();
  const args = [options.model, "--engine", options.engine];
  if (options.device) args.push("--device", options.device);
  if (options.trust) args.push("--trust-remote-code");
  let app = null, restored = false;
  const restore = () => {
    if (restored) return;
    restored = true;
    try {
      stdout.write("\x1b[?2004l\x1b[?25h");
      stdin.setRawMode(false);
    } catch {
      // the terminal is gone
    }
  };
  const done = new Promise((resolve) => {
    const backend = new Backend(options.python.trim().split(/\s+/), args, {
      onEvent: (event) => app && app.onEvent(event),
      onStray: (text) => app && app.onStray(text),
      onExit: (code, error) => app && app.onExit(code, error),
    });
    stdin.setRawMode(true);
    stdin.resume();
    stdout.write("\x1b[?2004h");
    app = new App({
      terminal: { write: (s) => stdout.write(s), size: () => [stdout.columns || 80, stdout.rows || 24] },
      backend, history, model: options.model,
      mode: options.mode,
      colour: !("NO_COLOR" in process.env),
      legacy: process.platform === "win32" && !process.env.WT_SESSION && !process.env.TERM_PROGRAM,
      onClose: (code) => {
        // The keyboard stays ours until the session has ended: a Ctrl+C typed
        // meanwhile must not reach the terminal as a signal.
        stdout.write("\x1b[?2004l\x1b[?25h");
        saveHistory(history);
        backend.stop(app.info ? 5000 : 500).then(() => resolve(code));   // not yet loaded: no need to wait
      },
    });
    let batch = [];
    stdin.on("keypress", (str, key) => {
      batch.push([str, key]);
      if (batch.length === 1)
        setImmediate(() => {
          const keys = batch;
          batch = [];
          app.onKeys(keys);
        });
    });
    stdout.on("resize", () => app.render());
    const signals = { SIGINT: 2, SIGTERM: 15, SIGHUP: 1 };
    for (const [signal, number] of Object.entries(signals)) process.on(signal, () => app.close(128 + number));
    process.on("exit", restore);
  });
  return done;
}

main().then((code) => process.exit(code), (error) => {
  console.error(error);
  process.exit(1);
});
