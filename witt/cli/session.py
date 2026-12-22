"""
The session: the model, the stored prompts and the Python namespace that
COMMAND mode runs in. It prints to ``sys.stdout`` and shows token views through
a callback, so the same session serves the full-screen REPL and the plain one.
"""
from __future__ import annotations

import ast
import builtins
import itertools
import keyword
import linecache
import re
import sys
import traceback
from typing import Any, Callable, Dict, List, Set

from .tokens import TokenView
from .width import clean

HELP = """\
=== COMMAND MODE HELP ===

Built-in variables:
  m, model   - the loaded model (witt.Model); witt.prompt(...) uses it too
  tokenizer  - its tokenizer
  prompts    - all stored prompts, from INSTRUCT and CHAT mode (PromptList)
  witt, torch

Built-in functions:
  inspect(p)       - show the tokens of a prompt, a generation or a text
  generate(p, n)   - the prompt's text and n more tokens (default 32), with its edits
  last()           - the most recent prompt
  struct           - the model's structure
  help             - this text

Prompts:
  prompts[0], prompts[-1], prompts.last, len(prompts)
  p.text, p.tokens, p.token_ids

Chats (CHAT mode keeps each conversation as one entry of prompts):
  c = prompts[-1]                  c.user, c.assistant: the messages, oldest first
  c[c.assistant[-1]][3].resid_post           the last answer's tokens
  c[c.assistant[-1].reasoning][3].resid_post the reasoning before it
  c = c.add_user("And then?")      a new chat, with the edits of c
  generate(c, 200)                 its answer
  env.answer_tokens = 500          the longest answer in CHAT mode (2048)

Activations: p[token][layer].module, used as a torch tensor
  h = p[-1][3].resid_post          a value: h.shape, h.norm(), torch.topk(h, 5)
  p[-1][3].resid_post += v         an in-place operation edits the prompt
  p[2][3].resid_post = q[2][3].resid_post
  q = p.step()                     a new prompt: p and the next token, with p's edits

Keys:
  ESC          the next mode: COMMAND (>>>), INSTRUCT (>), CHAT (chat>)
  Enter        run the command / store the prompt / send the message
               (Alt+Enter: a line break)
  Tab          complete a name: p[-1][3].res<Tab>; at the start of a line, indent
  Up, Down     history
  Ctrl+C       interrupt a running command; at the prompt, drop the line
  Ctrl+D, q    exit

With --vim (or WITT_VIM=1) the input has vim keys: ESC for normal mode, then
h l w b e 0 $ f t, d c y with a move or an object (dw ci" yy), x r p u . and
i a o to insert again; ESC in normal mode goes to the next mode.
"""


class PromptList(list):
    """The prompts stored from INSTRUCT and CHAT mode, oldest first."""

    @property
    def last(self):
        return self[-1] if self else None

    def __repr__(self) -> str:
        return "PromptList([" + ", ".join(repr(p) for p in self) + "])"


class Shown:
    """A value that prints itself when it is the result of a command, the way
    typing ``help`` shows the help."""

    def __init__(self, show: Callable[[], None]):
        self._show = show

    def __call__(self, *about) -> None:
        if about:                               # help(x): Python's own
            import pydoc
            pydoc.help(*about)
        else:
            self._show()

    def __repr__(self) -> str:
        return "<shown when entered at the prompt>"


class InspectResult(TokenView):
    """What ``inspect`` returns: the token view, redrawn at the terminal's
    width whenever it is displayed."""

    def __repr__(self) -> str:
        return f"InspectResult({len(self)} tokens)"


class Arriving:
    """Prints a text while its tokens arrive (called with all of them so far).
    A character whose bytes are spread over tokens is printed with its last;
    what would control the terminal is not let through."""

    def __init__(self, tokenizer):
        self._decode, self._context, self._shown = tokenizer.decode, 0, 0

    def __call__(self, ids: List[int], end: bool = False) -> None:
        before = self._decode(ids[self._context:self._shown])
        now = self._decode(ids[self._context:])       # with what came before it: spaces depend on it
        if len(now) > len(before) and (end or not now.endswith("\ufffd")):
            new = re.split(r"([\n\t])", now[len(before):].replace("\r\n", "\n"))
            print("".join(s if s in "\n\t" else clean(s) for s in new), end="", flush=True)
            self._context, self._shown = self._shown, len(ids)


class ProtectedNamespace(dict):
    """A namespace whose built-in names cannot be reassigned or deleted."""

    def __init__(self, protected: Set[str]):
        super().__init__()
        self._protected, self._locked = protected, False

    def lock(self) -> None:
        self._locked = True

    def _check(self, key, what: str) -> None:
        if self._locked and key in self._protected:
            raise NameError(f"Cannot {what} protected variable '{key}'")

    def __setitem__(self, key, value):
        self._check(key, "reassign")
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._check(key, "delete")
        super().__delitem__(key)

    def update(self, *args, **kwargs):
        for key in dict(*args, **kwargs):
            self._check(key, "reassign")
        super().update(*args, **kwargs)


class Quit(Exception):
    """Raised by ``exit()`` and ``quit()`` in the namespace."""


class Session:
    PROTECTED = {"prompts", "env", "inspect", "last", "help", "struct"}
    #: the most tokens an answer in CHAT mode has
    answer_tokens = 2048

    def __init__(self, model, show_tokens: Callable[[TokenView], None]):
        import torch

        import witt
        self.model, self.tokenizer = model, model.tokenizer
        self.prompts = PromptList()
        self._chat = None                       # the conversation of CHAT mode, as it is now
        self._show_tokens = show_tokens
        self._inputs = itertools.count(1)
        self._shown: List[Any] = []             # views already displayed by this command
        self.namespace = ProtectedNamespace(self.PROTECTED)
        self.namespace.update({
            "__name__": "__witt__", "__builtins__": __builtins__,
            "witt": witt, "torch": torch,
            "m": model, "model": model, "tokenizer": self.tokenizer,
            "prompts": self.prompts, "env": self,
            "inspect": self.inspect, "generate": self.generate,
            "last": lambda: self.prompts.last,
            "help": Shown(lambda: print(HELP, end="")),
            "struct": Shown(self.structure),
            "exit": self._quit, "quit": self._quit,
        })
        self.namespace.lock()

    @staticmethod
    def _quit(*_):
        raise Quit

    # -- built-ins ---------------------------------------------------------------------
    def add_prompt(self, text: str):
        """Store a prompt from INSTRUCT mode."""
        prompt = self.model.prompt(text)
        self.prompts.append(prompt)
        return prompt

    def reply(self, message: str) -> None:
        """One turn in CHAT mode: the model's answer to a message, printed as it
        is generated. The conversation is one entry of ``prompts``: with every
        turn the chat that has it takes the place of the one before. A turn
        that is interrupted, or fails, leaves the conversation as it was."""
        import witt
        before = self._chat
        chat = (self.model.chat([{"role": "user", "content": message}]) if before is None
                else before.add_user(message))
        answer, show = chat.generate(self.answer_tokens, stop=True), Arriving(self.tokenizer)
        try:
            witt.monitor(answer).run(lambda ev: show(ev.token_ids))
            ids = answer.token_ids
            ended = ids[-1] in self.model.eos_ids
            show(ids[:-1] if ended else ids, end=True)   # the last token is not fed back: no event has it
        except BaseException:
            print("\n[this turn is not kept]")
            raise
        print("" if ended else f"\n[cut after {len(ids)} tokens: env.answer_tokens]")
        self._chat = chat.add_assistant(answer)
        at = next((i for i, p in enumerate(self.prompts) if p is before), None)
        if at is None:
            self.prompts.append(self._chat)
        else:
            self.prompts[at] = self._chat

    def end_chat(self) -> None:
        """CHAT mode was left: the next message starts a conversation. The one
        so far stays in ``prompts``."""
        self._chat = None

    def inspect(self, what) -> Any:
        """Show the tokens of a prompt, a generation, a text, or each of several."""
        if isinstance(what, (list, tuple)) or type(what).__name__ in ("PromptGroup", "GroupGeneration"):
            return [self.inspect(p) for p in what]
        if isinstance(what, str):
            ids = self.tokenizer(what)["input_ids"]
        elif hasattr(what, "token_ids"):
            ids = what.token_ids
        else:
            raise TypeError(f"inspect() takes a prompt, a generation or a text, "
                            f"not {type(what).__name__}")
        view = InspectResult.of(self.tokenizer, ids)
        self._display(view)
        return view

    def generate(self, prompt, max_new_tokens: int = 32, **options) -> str:
        """The prompt's text and its continuation (up to where the model ends
        it), with the prompt's edits applied. ``prompt`` may be a text."""
        if isinstance(prompt, str):
            prompt = self.model.prompt(prompt)
        if not options.get("latent"):
            options.setdefault("stop", True)
        return prompt.text + prompt.generate(max_new_tokens, **options).text

    def structure(self) -> None:
        print(repr(self.model))
        for name, value in vars(self.model.spec).items():
            print(f"  {name} = {value!r}")
        module = getattr(self.model.engine, "model", None)
        if module is not None:
            print(module)

    # -- running a command -------------------------------------------------------------
    def _display(self, value) -> None:
        if value is None:
            return
        if isinstance(value, list) and value and all(isinstance(v, TokenView) for v in value):
            for v in value:
                self._display(v)
        elif isinstance(value, TokenView):
            if not any(value is v for v in self._shown):
                self._shown.append(value)
                sys.stdout.flush()
                self._show_tokens(value)
        elif isinstance(value, Shown):
            value()
        else:
            print(repr(value))

    def execute(self, source: str) -> None:
        """Run ``source`` in the namespace, under ``with model:``. The value of a
        final expression is displayed, as at the Python prompt. Errors are
        printed, not raised; ``Quit`` is raised by ``exit()``."""
        name = f"<witt-{next(self._inputs)}>"
        linecache.cache[name] = (len(source), None, source.splitlines(True), name)
        self._shown = []
        try:
            tree = ast.parse(source, name, "exec")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with self.model:
                exec(compile(tree, name, "exec"), self.namespace)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), name, "eval"), self.namespace)
                    self._display(value)
                    if value is not None and not isinstance(value, Shown):
                        dict.__setitem__(self.namespace, "_", value)
        except Quit:
            raise
        except SystemExit:
            raise Quit from None
        except KeyboardInterrupt:
            print("KeyboardInterrupt", file=sys.stderr)
        except BaseException as exc:
            self._report(exc)
        finally:
            sys.stdout.flush(), sys.stderr.flush()

    def complete(self, what: str) -> List[str]:
        """The names the last part of ``what`` may become: variables, built-ins
        and keywords, or the attributes of what stands before the last dot
        (``p[-1][3].`` gives the modules). Nothing is called to find them."""
        if "." not in what:
            names = set(self.namespace) | set(dir(builtins)) | set(keyword.kwlist)
            typed = what
        else:
            base, _, typed = what.rpartition(".")
            if not base or "(" in base:
                return []
            names = set(dir(eval(base, self.namespace)))
        return sorted(n for n in names if n.startswith(typed)
                      and (typed.startswith("_") or not n.startswith("_")))

    @staticmethod
    def _report(exc: BaseException) -> None:
        """Print a traceback of the user's code: without the frames of this REPL."""
        here = __file__.rsplit("session", 1)[0]
        top = traceback.TracebackException.from_exception(exc)
        if isinstance(exc, SyntaxError) and (exc.filename or "").startswith("<witt-"):
            top.stack = traceback.StackSummary.from_list([])    # the input did not parse: no frames
        part, seen = top, set()
        while part is not None and id(part) not in seen:        # the chain of causes too
            seen.add(id(part))
            part.stack = traceback.StackSummary.from_list(
                [f for f in part.stack if not f.filename.startswith(here)])
            part = part.__cause__ or part.__context__
        sys.stdout.flush()
        print("".join(top.format()), end="", file=sys.stderr)

    @property
    def variables(self) -> Dict[str, Any]:
        """The user's own variables."""
        return {k: v for k, v in self.namespace.items()
                if k not in self.PROTECTED and not k.startswith("__")}
