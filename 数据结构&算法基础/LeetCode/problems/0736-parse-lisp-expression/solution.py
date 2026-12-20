import re
from collections import defaultdict


class Solution:
    def evaluate(self, expression):
        tokens = re.findall(r"[()]|[^ ()]+", expression)
        env = defaultdict(list)
        i = 0

        def read():
            nonlocal i
            token = tokens[i]
            i += 1
            if token != "(":
                return env[token][-1] if token[0].isalpha() else int(token)
            op = tokens[i]
            i += 1
            if op == "let":
                frame = []
                while tokens[i][0].isalpha() and tokens[i + 1] != ")":
                    name = tokens[i]
                    i += 1
                    value = read()
                    env[name].append(value)
                    frame.append(name)
                result = read()
                for name in reversed(frame):
                    env[name].pop()
            else:
                a = read()
                b = read()
                result = a + b if op == "add" else a * b
            i += 1
            return result

        return read()
