"""Conservative normalization of C and C++ code, and 5-token shingles.

Normalization removes comments and formatting only. Identifiers, numbers, strings, operators and preprocessor words are all kept, so two functions are 'the same' only when they have the same tokens in the same order.
"""

import re

import numpy as np

SHINGLE = 5

TOKEN = re.compile(
    r"""(?P<comment>//[^\n]*|/\*(?s:.*?)\*/)
      | "(?:\\.|[^"\\\n])*"                      # string
      | '(?:\\.|[^'\\\n])*'                      # character
      | [A-Za-z_]\w*                             # name or keyword
      | \.?\d(?:[eEpP][+-]|[\w.])*               # number
      | >>=|<<=|\.\.\.|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|::|\#\#
      | \S
    """,
    re.VERBOSE,
)


def tokenize(code):
    return [m.group(0) for m in TOKEN.finditer(code) if m.lastgroup != "comment"]


KEYWORDS = set("alignas alignof asm auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false float for friend goto if inline int long mutable namespace new noexcept nullptr operator private protected public register return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile wchar_t while NULL".split())


def abstract(tokens):
    """Replace names, numbers and strings by placeholders. Used only to estimate how many renamed copies may be missed."""
    out = []
    for t in tokens:
        if t[0].isalpha() or t[0] == "_":
            out.append(t if t in KEYWORDS else "ID")
        elif t[0].isdigit():
            out.append("NUM")
        elif t[0] in "\"'":
            out.append("STR")
        else:
            out.append(t)
    return out


def shingle_sets(token_lists, k=SHINGLE):
    """For each function, the sorted unique hashes of its k-token windows. Deterministic: token numbers follow the order of the input."""
    vocabulary = {}
    powers = np.array([pow(1_000_003, i, 2**64) for i in range(k)], dtype=np.uint64)
    sets = []
    with np.errstate(over="ignore"):
        for tokens in token_lists:
            ids = np.fromiter((vocabulary.setdefault(t, len(vocabulary) + 1) for t in tokens), dtype=np.uint64, count=len(tokens))
            if len(ids) == 0:
                sets.append(ids)
                continue
            width = min(k, len(ids))
            windows = np.lib.stride_tricks.sliding_window_view(ids, width)
            sets.append(np.unique((windows * powers[:width]).sum(axis=1, dtype=np.uint64)))
    return sets
