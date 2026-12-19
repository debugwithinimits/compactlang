"""
Parser for the Compact Intermediate Language.
Converts compact symbolic specs into an AST the transpiler can process.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeType(Enum):
    """Types of nodes in the parse tree."""
    TASK = "task"
    OPERATION = "operation"
    PIPE = "pipe"
    SCHEMA = "schema"
    REF = "ref"
    LITERAL = "literal"
    OUTPUT = "output"
    VARIABLE = "variable"
    LIST = "list"
    DICT = "dict"


@dataclass
class ParseNode:
    """A node in the parse tree."""
    type: NodeType
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    children: list[ParseNode] = field(default_factory=list)
    raw: str = ""

    def __repr__(self) -> str:
        if self.children:
            return f"{self.type.value}:{self.name}({self.args}) -> [{len(self.children)} children]"
        return f"{self.type.value}:{self.name}({self.args})"


class CompactParser:
    """
    Parses the compact intermediate language into a structured AST.

    Syntax:
        @operation:name(key=val)
        @operation:name | @next:op
        @ref:deployment.data
        @schema:name { field:type, ... }

    Each @-prefixed token starts a new top-level operation.
    Pipe (|) chains operations in sequence.
    """

    def parse(self, spec: str) -> ParseNode:
        """Parse a compact language spec string into an AST."""
        tokens = self._tokenize(spec)
        root = ParseNode(type=NodeType.TASK, name="root", raw=spec)
        pos = [0]  # mutable position counter

        def peek() -> str | None:
            if pos[0] < len(tokens):
                return tokens[pos[0]]
            return None

        def pop() -> str | None:
            tok = peek()
            pos[0] += 1
            return tok

        def skip_newlines() -> None:
            while peek() == "\n":
                pop()

        def parse_operation() -> ParseNode | None:
            """Parse @name:subname(args)."""
            tok = pop()  # consumes the @token
            if tok is None or not tok.startswith("@"):
                return None

            name = tok[1:]  # strip @

            # @ref:target
            if name.startswith("ref:"):
                return ParseNode(type=NodeType.REF, name=name[4:], raw=tok)

            # @schema:name { ... }
            if name.startswith("schema:"):
                schema_name = name[7:]
                # parse body { field:type, ... }
                fields: dict[str, str] = {}
                if peek() == "{":
                    pop()
                    while peek() is not None and peek() != "}":
                        skip_newlines()
                        if peek() in ("}", ",", None):
                            pop() if peek() == "," else None
                            continue
                        fname = pop()
                        ftype = "string"
                        if peek() and peek() not in (",", "}", "\n", None):
                            ftype = pop()
                        fields[fname] = ftype
                        if peek() == ",":
                            pop()
                    if peek() == "}":
                        pop()
                return ParseNode(
                    type=NodeType.SCHEMA, name=schema_name,
                    args={"fields": fields}, raw=tok
                )

            # @varX
            if name.startswith("var"):
                return ParseNode(type=NodeType.VARIABLE, name=name, raw=tok)

            # Regular operation: @name:subname(args)?
            node_name = name
            args: dict[str, Any] = {}

            if peek() == "(":
                pop()  # consume (
                while peek() is not None and peek() != ")":
                    skip_newlines()
                    if peek() in (")", ",", None):
                        if peek() == ",":
                            pop()
                        continue
                    key_tok = pop()
                    if key_tok and peek() == "=":
                        pop()  # consume =
                        val = parse_value()
                        args[key_tok] = val
                    else:
                        # positional arg — put it back
                        pos[0] -= 1
                        val = parse_value()
                        if val is not None:
                            args[f"_arg{len(args)}"] = val
                if peek() == ")":
                    pop()

            return ParseNode(type=NodeType.OPERATION, name=node_name, args=args, raw=tok)

        def parse_value() -> Any:
            """Parse a single value token."""
            tok = pop()
            if tok is None:
                return None
            # Quoted string
            if tok.startswith(("'", '"')):
                return tok[1:-1]
            # Numeric
            try:
                return int(tok) if "." not in tok else float(tok)
            except ValueError:
                pass
            # Boolean / null
            if tok == "true":
                return True
            if tok == "false":
                return False
            if tok in ("null", "None"):
                return None
            # List
            if tok == "[":
                vals = []
                while peek() is not None and peek() != "]":
                    if peek() == ",":
                        pop()
                        continue
                    vals.append(parse_value())
                if peek() == "]":
                    pop()
                return vals
            # Dict inline
            if tok == "{":
                d: dict[str, Any] = {}
                while peek() is not None and peek() != "}":
                    skip_newlines()
                    if peek() in ("}", ",", None):
                        if peek() == ",":
                            pop()
                        continue
                    k = pop()
                    if peek() == "=":
                        pop()
                        d[k] = parse_value()
                    else:
                        d[k] = True
                if peek() == "}":
                    pop()
                return d
            return tok

        # Main parse loop: collect all operations
        while pos[0] < len(tokens):
            skip_newlines()
            tok = peek()
            if tok is None:
                break

            if tok == "|":
                pop()
                child = parse_operation()
                if child:
                    root.children.append(child)
                continue

            if tok.startswith("@"):
                child = parse_operation()
                if child:
                    root.children.append(child)
                continue

            if tok in ("[", "{"):
                child = parse_value()
                if isinstance(child, (list, dict)):
                    root.children.append(ParseNode(
                        type=NodeType.LIST if isinstance(child, list) else NodeType.DICT,
                        name="inline", args={"value": child}, raw=str(child)
                    ))
                continue

            # Skip anything unexpected
            pop()

        return root

    def _tokenize(self, spec: str) -> list[str]:
        """Break spec string into tokens."""
        tokens: list[str] = []
        i = 0
        n = len(spec)

        while i < n:
            ch = spec[i]

            # Whitespace (except newline)
            if ch in " \t\r":
                i += 1
                continue

            # Newline
            if ch == "\n":
                tokens.append("\n")
                i += 1
                continue

            # Single-char operators
            if ch in "|,=()[]{}":
                tokens.append(ch)
                i += 1
                continue

            # Arrow
            if ch == "-" and i + 1 < n and spec[i + 1] == ">":
                tokens.append("->")
                i += 2
                continue

            # Quoted strings
            if ch in ('"', "'"):
                quote = ch
                i += 1
                start = i
                while i < n and spec[i] != quote:
                    if spec[i] == "\\":
                        i += 1
                    i += 1
                tokens.append(f"{quote}{spec[start:i]}{quote}")
                i += 1
                continue

            # @-prefixed tokens (including bracket suffixes like [desc])
            if ch == "@":
                start = i
                i += 1
                while i < n and (spec[i].isalnum() or spec[i] in ":_-."):
                    i += 1
                # Grab trailing [...] as part of the token
                while i < n and spec[i] == "[":
                    depth = 0
                    j = i
                    while j < n:
                        if spec[j] == "[":
                            depth += 1
                        elif spec[j] == "]":
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    if depth == 0:
                        i = j + 1
                    else:
                        break
                tokens.append(spec[start:i])
                continue

            # Word tokens (alphanumeric, underscores, hyphens, dots)
            if ch.isalnum() or ch in "_-.":
                start = i
                while i < n and (spec[i].isalnum() or spec[i] in "_-."):
                    i += 1
                tokens.append(spec[start:i])
                continue

            # Skip unknown
            i += 1

        return tokens
