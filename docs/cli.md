# The witt REPL

An interactive session with a model, in the terminal:

```bash
python -m witt Qwen/Qwen3-0.6B            # or `witt ...` once the package is installed
python -m witt                            # asks for the model id
python -m witt MODEL --engine sglang      # torch (default), sglang or vllm
python -m witt MODEL --screen             # the full-screen interface (below)
python -m witt MODEL --tui                # the Node.js interface (below)
python -m witt MODEL --vim                # vim keys in the input (below)
python -m witt MODEL --chat               # start in CHAT mode (or --instruct)
```

The model runs on a CUDA GPU if there is one, else on an Apple GPU, else on the
CPU; `--device` chooses. `--trust-remote-code` runs the Python code a checkpoint
brings along for its model: only for one you trust.

It works like the Python prompt: in the terminal as it is, so output stays in
the terminal's own scrollback and selecting, copying and scrolling are the
terminal's. It needs nothing beyond the Python standard library, and is written
for Linux, macOS and Windows 10 or later (any terminal that understands escape
sequences). The Windows code has not been run yet.

## Three modes

**ESC** goes from one to the next.

| mode | prompt | what a line is |
|---|---|---|
| COMMAND | `>>>` | Python, in a namespace that holds the model and the stored prompts |
| INSTRUCT | `>` | a text: stored as a prompt in `prompts`, and shown token by token |
| CHAT | `chat>` | a message: the model's answer is printed as it is generated |

```
> The capital of Australia is
The capital of Australia is
·  ·       ·  ·         ·
>>> p = prompts[0]
>>> p[-1][3].resid_post.norm()
tensor(19.7644)
>>> p[3][2].resid_post = prompts[1][3][2].resid_post
>>> generate(p, 8)
```

In CHAT mode the messages are one conversation, until the mode is left. It is
stored too, as one entry of `prompts`: a `witt.Chat`, with every message's
tokens, whose states can be read and edited like any prompt's:

```
chat> What is the capital of Australia?
Canberra.
chat> And of Peru?
Lima.
>>> c = prompts[-1]
>>> c[c.assistant[0]][20].resid_post.shape      # the first answer, layer 20
torch.Size([4, 1024])
>>> c[c.user[1]][20].resid_post += v            # steer the second question ...
>>> generate(c.add_user("Are you sure?"), 200)  # ... and go on from there
```

An answer ends where the model ends it, or after 2048 tokens
(`env.answer_tokens = 500` sets another limit; a note says that it was cut).
Ctrl+C stops it: the conversation is then as it was before that message.

A `·` marks the first cell of each token; a token that does not fit on a row
moves to the next one. A token that is a line break has its marker at the end
of the row it ends.

COMMAND mode runs every line under `with m:`, so `witt.prompt("...")` works as
well as `m.prompt("...")`. A statement that is not finished continues on the
next line (`...`); a blank line ends an indented block, as at the Python
prompt. A command owns the terminal while it runs: it can call `input()` or a
debugger, and Ctrl+C interrupts it.

| name | what it is |
|---|---|
| `m`, `model` | the loaded `witt.Model` |
| `tokenizer` | its tokenizer |
| `prompts` | the prompts stored from INSTRUCT mode and the conversations of CHAT mode (`prompts.last`) |
| `inspect(x)` | show the tokens of a prompt, a generation, a text, or a list of them |
| `generate(p, n=32)` | the text of a prompt (or a text) and up to `n` more tokens (it ends where the model ends it), with the prompt's edits |
| `last()` | the most recent prompt |
| `help`, `struct` | the help text (`help(x)` is Python's); the model's structure |
| `witt`, `torch` | the libraries |
| `_` | the last result |

`prompts`, `inspect`, `last`, `help`, `struct` and `env` cannot be reassigned.

## Keys

| key | action |
|---|---|
| ESC | the next mode: COMMAND, INSTRUCT, CHAT (the line being typed is dropped) |
| Enter | run the command / store the prompt / send the message |
| Alt+Enter | a line break inside the input |
| Tab | complete a name or an attribute: `p[-1][3].res` + Tab gives `resid_` and lists `resid_mid resid_post resid_pre`. At the start of a line, and in the other modes, four spaces |
| Up, Down | history (per mode, kept between sessions); inside a multi-line input, move between its lines |
| Left, Right, Home, End, Ctrl+Left/Right | move the cursor |
| Backspace, Delete, Ctrl+W, Ctrl+U, Ctrl+K | delete a character, a word, to the start, to the end |
| Ctrl+L | clear the screen |
| Ctrl+C | interrupt a running command; at the prompt, drop the line |
| Ctrl+D, `q`, `quit`, `exit` | exit (`q` is a variable if you assign one) |

A paste is inserted as one input: a prompt's line breaks become spaces, code
keeps its lines. The history is in `~/.witt_history` (`$WITT_HISTORY` names
another file; empty keeps none). `NO_COLOR` turns the dimming of markers off.

## Vim keys: `--vim`

With `--vim` (or `WITT_VIM=1` in the environment) the input is edited as in
vim. It starts in insert mode, where every key works as described above; ESC
goes to normal mode, where keys are commands. The cursor is a bar while
inserting and a block in normal mode.

| keys | what they do |
|---|---|
| `h` `l` `0` `^` `$` | a character left or right; the line's start, first non-blank, end |
| `w` `b` `e`, `W` `B` `E` | by word; by blank-separated word |
| `f`x `F`x `t`x `T`x `;` `,` | to a character on the line; again; again the other way |
| `j` `k` `gg` `G` | between the lines of the input; on its first and last line, `k` and `j` browse the history |
| `d` `c` `y` + a move | delete, change, yank: `dw` `d$` `ct)` `y2w`; `dd` `cc` `yy` take whole lines |
| ... + an object | `iw` `aw` `iW` `aW`, `i"` `a"` (also `'` and `` ` ``), `i(` `a(` (also `[` `{` `<`, `ib` `iB`): `ci"` `di(` `yiw` |
| `x` `X` `D` `C` `Y` `s` `S` | short for `dl` `dh` `d$` `c$` `yy` `cl` `cc` |
| `r`x `~` `J` | replace a character; switch case; join the next line |
| `p` `P` | put what was last deleted or yanked after or before the cursor (kept from one input to the next) |
| `i` `a` `I` `A` `o` `O` | insert: here, after, at the line's start or end, on a new line below or above |
| `u` Ctrl+R `.` | undo, redo, repeat the last change |
| a number first | repeats: `3w` `2dd` `d2w` `5x` |
| Enter | run the command / store the prompt / send the message, inserting or in normal mode |
| ESC | in normal mode: COMMAND, INSTRUCT, CHAT, the next of them |

Not there: visual mode, named registers, marks, search, `:` commands, macros.

Since ESC is a key here, the Alt combinations that a terminal sends as ESC and
a letter (Alt+B, Alt+F, Alt+Backspace) are read as ESC and that key.

## Full screen: `--screen`

The same session, drawn as a full-screen program (the alternate screen, as
`less` and `vim` use):

* the mouse wheel scrolls the content a line at a time, PageUp and PageDown a
  screen; a line says how far the view is from the newest content
  (`── 3 more lines below ──`), and new content brings the view back to it;
* text and token views are re-wrapped when the terminal is resized;
* everything the process prints is content, whoever prints it (Python, a C
  library, an engine's worker process): descriptors 1 and 2 go to a pipe that
  the renderer reads, so nothing can write over the frame.

Here a command's `input()` reads a line without showing it, and the terminal's
own selection needs the terminal's modifier key (usually Shift), since the
mouse is reported to the program.

## The Node.js interface: `--tui`

The same session behind an interface written in JavaScript: an input box at
the bottom, the transcript above it in the terminal's own scrollback.

```
╭──────────────────────────────────────────────╮
│ ◆ witt  Qwen/Qwen3-0.6B                      │
│   28 layers · d=1024 · TorchBackend · cuda   │
╰──────────────────────────────────────────────╯

> The capital of Australia is
  ⎿ The capital of Australia is
    ·  ·       ·  ·         ·
    prompts[0] · 5 tokens

>>> prompts[0][-1][3].resid_post.norm()
  ⎿ tensor(19.7644)

╭──────────────────────────────────────────────╮
│ >>> generate(prompts[0], 8)                  │
╰──────────────────────────────────────────────╯
  COMMAND · esc to switch · tab to complete · /help      1 prompt
```

```bash
python -m witt MODEL --tui                               # needs `node` on PATH (or $WITT_NODE)
node witt/cli/tui/main.mjs MODEL --python /path/to/python   # the same, started from Node
```

It needs Node.js 18 or later and no packages. The modes, the token view, the
namespace, the history file and `NO_COLOR` are those of the Python REPL. What
differs:

* the input is a box that grows with its text; Alt+Enter or Ctrl+J breaks a
  line (in INSTRUCT and CHAT mode also a backslash before Enter), and a prompt
  or a message may have several lines: a paste keeps its line breaks;
* Shift+Tab goes to the next mode as ESC does, and each mode keeps its own draft;
* a line that starts with `/` is a command of the interface: `/help`,
  `/prompts`, `/vars`, `/struct`, `/mode`, `/clear`, `/exit`; typing `/` lists
  them and Tab completes;
* while a command runs, a line shows for how long; Ctrl+C interrupts it. At an
  empty input, Ctrl+C twice leaves;
* output that ends without a line break (an answer being generated, a progress
  bar) is shown under the transcript until its line is finished; a carriage
  return restarts it;
* when a command reads a line (`input()`, a debugger), the box asks for it.

The session runs in a Python process (`python -m witt.cli --serve`) that the
interface starts and talks to in JSON lines over its standard input and output;
`witt/cli/server.py` lists the messages. Whatever Python prints becomes
messages, in order; what a library or a child process writes to the descriptors
directly arrives on the error pipe and is shown as output too.

## Without a terminal

When input or output is not a terminal (a pipe, a file, `TERM=dumb`), or with
`--plain`, the REPL reads lines and prints results, with no escape sequences.
Every line is Python; a line that starts with `> ` is an INSTRUCT prompt (with
`--instruct`, every line is), one that starts with `chat> ` is a message (with
`--chat`, every line is). Messages in a row are one conversation; any other line
ends it.

```bash
printf '> The capital of Australia is\nprompts[0][-1][3].resid_post.norm()\n' | python -m witt MODEL
```

## How it is built

The files of `witt/cli`:

| file | what it does |
|---|---|
| `terminal.py` | the terminal per platform: keys one at a time, writes, size, input modes (`termios` on Unix, the console API through `ctypes` on Windows) |
| `keys.py` | characters to events: keys, the wheel, pastes |
| `editor.py` | the input: text, cursor, history, completion; knows nothing of the terminal |
| `vim.py` | the same input with vim's normal mode: counts, moves, operators, objects, undo, repeat |
| `width.py` | text measured in terminal cells (a CJK character is two, a combining mark none) |
| `tokens.py` | the token view |
| `session.py` | the namespace, running a command, completion candidates |
| `repl.py` | the loop, and its three views: inline, full screen, plain |
| `screen.py` | full screen: the frame (content, scroll window, input); only changed rows are written |
| `capture.py` | full screen: descriptors 1 and 2 into the content |
| `server.py` | the session for an interface in another process: JSON lines in and out |
| `tui/` | the Node.js interface: `main.mjs` (start, keys), `app.mjs` (modes, requests, events), `render.mjs` (the live region), `editor.mjs`, `width.mjs`, `backend.mjs` |

One loop serves every view. The inline view draws only the input being edited:
it moves up to the input's first row, erases to the end of the screen and
writes the input again, so a key costs a few dozen bytes and nothing above the
input is ever touched.

The full-screen view describes the screen once (a list of content items, a
scroll offset, the input) and computes a frame from it for the current size.
Drawing compares that frame with the one on the terminal and rewrites the rows
that differ: a key costs one row. When output only pushes the content up, the
terminal scrolls its rows and the new ones are written. The terminal's size is
checked ten times a second, so a resize is redrawn without signals, also while
a command runs.

The Node.js interface keeps a live region of a few rows under the transcript.
A draw moves to the region's first row, writes the transcript rows that are
waiting, then the region; a row that already reads as it should is passed over,
and no row reaches the terminal's last column, so nothing depends on how a
terminal wraps.

Tests: `tests/test_cli.py` runs the parts without a terminal, then the whole
REPL in a pseudo-terminal whose screen is read by a small emulator (`tests/vt.py`).
`tests/test_tui.py` does the same for the protocol and the Node.js interface
(`tests/tui/units.test.mjs` holds its unit tests, run by `node --test`); the
tests that need Node.js are skipped without it.
