#!/usr/bin/env python3
"""The ACM paper's file editing tool (App. B.2), for both arms. Switched on with EDIT_TOOL=1.

The schema follows the paper. The paper does not publish the code, so the behaviour follows the public tool of the
same name (Anthropic, SWE-agent, OpenHands): numbered `view`, `create` only for new files, `str_replace` only when
the text occurs exactly once, `insert` after a line, `undo_edit` for the last edit of a file.

Each call runs one small Python script inside the task container. What `undo_edit` needs is kept in the agent, not
in the container, so the model never finds backup files. Edits keep tabs, line endings and odd bytes as they are.
"""
from __future__ import annotations

import base64
import json
import shlex

EDIT_TOOL_NAME = "str_replace_editor"
_S = lambda t, d: {"type": t, "description": d}  # noqa: E731
EDIT_TOOL = {
    "type": "function",
    "function": {
        "name": EDIT_TOOL_NAME,
        "description": (
            "Read or edit files in the repository sandbox. Subcommands: 'view' inspects file or directory (file output "
            "is line-numbered), 'create' makes a new file, 'str_replace' swaps a unique substring, 'insert' adds text "
            "after a given line, 'undo_edit' reverts the most recent edit on a file."),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                            "description": "Which sub-command to run."},
                "path": _S("string", "Absolute path inside the sandbox (e.g. /testbed/django/db/...)."),
                "file_text": _S("string", "For 'create': full file contents."),
                "old_str": _S("string", "For 'str_replace': substring to replace (must be unique in the file)."),
                "new_str": _S("string", "For 'str_replace' / 'insert': new text."),
                "insert_line": _S("integer", "For 'insert': line number to insert AFTER (0 = top of file)."),
                "view_range": {"type": "array", "items": {"type": "integer"},
                               "description": "For 'view': optional [start, end] 1-indexed inclusive line range; -1 = EOF."},
            },
            "required": ["command", "path"],
        },
    },
}

# Runs in the container. Plain old Python on purpose: some images are old.
_SCRIPT = r'''
import base64, hashlib, json, os, sys
a = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
def done(ok, text, undo=None):
    r = json.dumps({"ok": ok, "text": text, "undo": undo})
    print("SRE:" + base64.b64encode(r.encode("utf-8")).decode("ascii"))
    sys.exit(0)
def fail(text): done(False, "ERROR: " + text)
cmd, path = a.get("command"), a.get("path")
if cmd not in ("view", "create", "str_replace", "insert", "undo_edit"):
    fail("unknown command %r. Use view, create, str_replace, insert or undo_edit." % (cmd,))
if not isinstance(path, str) or not path: fail("`path` is required.")
if not path.startswith("/"): fail("%s is not an absolute path. Did you mean /testbed/%s?" % (path, path))
def num(x, name):
    try: return int(x)
    except (TypeError, ValueError): fail("`%s` must be a whole number, got %r." % (name, x))
def enc(t): return t.encode("utf-8", "surrogateescape")
def sha(t): return hashlib.sha1(enc(t)).hexdigest()
def write(t):
    f = open(path, "wb"); f.write(enc(t)); f.close()
def numbered(lines, first): return "\n".join("%6d\t%s" % (first + i, l) for i, l in enumerate(lines))
def lines_of(t):
    l = t.split("\n")
    return l[:-1] if l[-1] == "" else l
def snippet(t, start, n):
    l = lines_of(t); lo = max(0, start - 4); hi = min(len(l), start + n + 4)
    return "The file %s has been edited. Lines %d to %d are now:\n%s\n" % (path, lo + 1, hi, numbered(l[lo:hi], lo + 1))
def main():
    if cmd == "create":
        if not isinstance(a.get("file_text"), str): fail("`file_text` is required for create.")
        if os.path.exists(path): fail("%s already exists. `create` only makes new files. Use str_replace or insert to change it." % path)
        d = os.path.dirname(path)
        if not os.path.isdir(d): os.makedirs(d)
        write(a["file_text"]); done(True, "File created: %s" % path, {"kind": "create", "sha": sha(a["file_text"])})
    if cmd == "undo_edit":
        u = a.get("_undo")
        if not u: fail("there is no edit to undo for %s." % path)
        t = open(path, "rb").read().decode("utf-8", "surrogateescape") if os.path.isfile(path) else None
        if t is None or sha(t) != u["sha"]: fail("%s was changed by another command after your last edit, so it cannot be undone safely." % path)
        if u["kind"] == "create": os.remove(path); done(True, "Undone: %s was removed again." % path)
        o = u["off"]; write(t[:o] + u["old"] + t[o + u["len"]:]); done(True, "The last edit to %s was undone." % path)
    if not os.path.exists(path): fail("%s does not exist." % path)
    if os.path.isdir(path):
        if cmd != "view": fail("%s is a directory. Only view works on directories." % path)
        if a.get("view_range"): fail("`view_range` does not work on a directory.")
        out = []; root = path.rstrip("/") or "/"
        for d, ds, fs in os.walk(root):
            ds[:] = sorted(x for x in ds if not x.startswith(".") and x != "__pycache__")
            out += [os.path.join(d, x) + "/" for x in ds] + [os.path.join(d, x) for x in sorted(fs) if not x.startswith(".")]
            if d != root: ds[:] = []
        done(True, "Files and folders in %s, up to 2 levels deep, hidden ones left out:\n%s\n" % (path, "\n".join(sorted(out))))
    raw = open(path, "rb").read()
    if b"\0" in raw: fail("%s is a binary file." % path)
    t = raw.decode("utf-8", "surrogateescape"); l = lines_of(t)
    if cmd == "view":
        r = a.get("view_range"); lo, hi = 1, len(l)
        if isinstance(r, str) and r.strip():
            try: r = json.loads(r)
            except ValueError: fail("`view_range` must be [start, end].")
        if r:
            if not isinstance(r, list) or len(r) != 2: fail("`view_range` must be [start, end].")
            lo, hi = num(r[0], "view_range"), num(r[1], "view_range")
            if hi == -1: hi = len(l)
            if lo < 1 or lo > max(1, len(l)): fail("start line %d is outside the file, which has %d lines." % (lo, len(l)))
            if hi < lo: fail("end line %d is before start line %d." % (hi, lo))
            hi = min(hi, len(l))
        done(True, "%s, lines %d to %d of %d:\n%s\n" % (path, lo, hi, len(l), numbered(l[lo - 1:hi], lo)))
    new = a.get("new_str")
    if new is not None and not isinstance(new, str): fail("`new_str` must be text.")
    crlf = "\r\n" in t
    if cmd == "str_replace":
        old = a.get("old_str"); new = new or ""
        if not isinstance(old, str) or not old: fail("`old_str` is required for str_replace and cannot be empty.")
        if crlf and old not in t and "\r" not in old: old, new = old.replace("\n", "\r\n"), new.replace("\r\n", "\n").replace("\n", "\r\n")
        if old == new: fail("`old_str` and `new_str` are the same, so nothing would change.")
        n = t.count(old)
        if n == 0: fail("`old_str` was not found in %s. It must match the file exactly, including spaces. Nothing was changed." % path)
        if n > 1:
            at, p = [], t.find(old)
            while p >= 0: at.append(t.count("\n", 0, p) + 1); p = t.find(old, p + len(old))
            fail("`old_str` occurs %d times in %s, starting on lines %s. Add more surrounding lines to make it unique. Nothing was changed."
                 % (n, path, ", ".join(map(str, at[:20]))))
        off = t.find(old)
    else:
        if new is None: fail("`new_str` is required for insert.")
        if a.get("insert_line") is None: fail("`insert_line` is required for insert.")
        k = num(a["insert_line"], "insert_line")
        if k < 0 or k > len(l): fail("`insert_line` %d is outside the file, which has %d lines." % (k, len(l)))
        eol = "\r\n" if crlf else "\n"
        if crlf: new = new.replace("\r\n", "\n").replace("\n", eol)
        if not new.endswith("\n"): new += eol
        off = sum(len(x) + 1 for x in l[:k]); old = ""
        if off > len(t): off = len(t); new = eol + new
    t2 = t[:off] + new + t[off + len(old):]
    write(t2)
    done(True, snippet(t2, t2.count("\n", 0, off), new.count("\n")), {"kind": "edit", "sha": sha(t2), "off": off, "old": old, "len": len(new)})
try: main()
except (IOError, OSError) as e: fail("%s: %s" % (type(e).__name__, e))
'''
_MAX_CMD = 120_000   # Linux allows 128 KB in one argument of a command


class EditTool:
    """One per task: keeps the undo history. `run` returns the same kind of result as env.execute."""

    def __init__(self, env):
        self.env, self.undo = env, {}

    def run(self, args: dict) -> dict:
        args = {k: v for k, v in (args if isinstance(args, dict) else {}).items() if k != "_undo"}
        path, cmd = args.get("path"), args.get("command")
        stack = self.undo.setdefault(path, []) if isinstance(path, str) else []
        if cmd == "undo_edit" and stack:
            args["_undo"] = stack[-1]
        payload = base64.b64encode(json.dumps(args).encode()).decode()
        # the container's own Python in isolated mode, so nothing in /testbed can shadow the standard library
        sh = (f"P=/opt/miniconda3/bin/python; [ -x $P ] || P=python3; $P -I -c {shlex.quote(_SCRIPT)} {payload}")
        if len(sh) > _MAX_CMD:
            return self._out("ERROR: this edit is too long for one call. Make it in smaller pieces.", 1)
        got = self.env.execute({"command": sh})
        line = next((x for x in str(got.get("output") or "").splitlines() if x.startswith("SRE:")), None)
        if line is None:     # timeout or a broken container: show what came back
            return {**got, "returncode": got.get("returncode") or 1, "exception_info": got.get("exception_info") or None}
        r = json.loads(base64.b64decode(line[4:]))
        if r["ok"] and cmd == "undo_edit":
            stack.pop()
        elif r["ok"] and r["undo"]:
            stack.append(r["undo"])
        # bytes that are not valid UTF-8 are shown as a replacement character, the file itself keeps them
        text = r["text"].encode("utf-8", "surrogateescape").decode("utf-8", "replace")
        return self._out(text, 0 if r["ok"] else 1)

    @staticmethod
    def _out(text, code):
        return {"output": text, "returncode": code, "exception_info": None}
