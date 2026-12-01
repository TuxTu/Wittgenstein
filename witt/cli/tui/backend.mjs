// The session: `python -m witt.cli --serve`, spoken to in JSON lines
// (witt/cli/server.py describes the protocol).

import { spawn } from "node:child_process";
import { StringDecoder } from "node:string_decoder";

/** Calls `handle(chunk)` once per line of `stream`, whatever the reads were. */
export function lines(stream, handle) {
  const decoder = new StringDecoder("utf8");
  let rest = "";
  stream.on("data", (data) => {
    const parts = (rest + decoder.write(data)).split("\n");
    rest = parts.pop();
    for (const part of parts) handle(part);
  });
  stream.on("end", () => {
    if (rest) handle(rest);
    rest = "";
  });
}

export class Backend {
  /** `command`: the Python to run, and the arguments that come before `-m`. */
  constructor(command, args, { onEvent, onStray, onExit }) {
    this.child = spawn(command[0], [...command.slice(1), "-m", "witt.cli", "--serve", ...args], {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    });
    this.exited = false;
    lines(this.child.stdout, (line) => {
      if (!line.trim()) return;
      let event;
      try {
        event = JSON.parse(line);
      } catch {
        onStray(line + "\n");           // not ours: show it
        return;
      }
      onEvent(event);
    });
    const decoder = new StringDecoder("utf8");
    this.child.stderr.on("data", (data) => onStray(decoder.write(data)));
    this.child.stdin.on("error", () => {});
    this.child.on("error", (error) => {
      if (!this.exited) onExit(null, error);
      this.exited = true;
    });
    // 'close', not 'exit': everything it wrote has been read by then.
    this.child.on("close", (code, signal) => {
      if (!this.exited) onExit(code === null ? 128 : code, signal ? new Error(`ended by ${signal}`) : null);
      this.exited = true;
    });
  }

  send(request) {
    if (!this.exited && this.child.stdin.writable) this.child.stdin.write(JSON.stringify(request) + "\n");
  }

  interrupt() {
    this.send({ op: "interrupt" });
  }

  /** Ask it to leave; if it has not after `grace` ms, end it. */
  stop(grace = 5000) {
    return new Promise((resolve) => {
      if (this.exited) return resolve();
      this.child.once("close", resolve);
      this.send({ op: "exit" });
      this.child.stdin.end();
      setTimeout(() => this.child.kill(), grace).unref();
      setTimeout(() => {
        this.child.kill("SIGKILL");
        resolve();
      }, grace + 2000).unref();
    });
  }
}
