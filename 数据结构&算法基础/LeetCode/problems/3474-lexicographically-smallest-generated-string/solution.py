class Solution:
    def generateString(self, str1, str2):
        m = len(str2)
        n = len(str1) + m - 1
        forced = [None] * n
        for i, flag in enumerate(str1):
            if flag == "T":
                for j, c in enumerate(str2, i):
                    if forced[j] not in (None, c):
                        return ""
                    forced[j] = c
        pi = [0] * m
        for i in range(1, m):
            j = pi[i - 1]
            while j and str2[j] != str2[i]:
                j = pi[j - 1]
            pi[i] = j + (str2[i] == str2[j])
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        go = {}
        for c in alphabet:
            row = []
            for j, t in enumerate(str2):
                row.append(j + 1 if t == c else row[pi[j - 1]] if j else 0)
            go[c] = row
        can_reset = all(any(row[j] == 0 for row in go.values()) for j in range(m))
        full = bytes([1]) * m + b"\0"
        ok = [full] * (n + 1)
        for i in range(n - 1, -1, -1):
            future = ok[i + 1]
            if i >= m - 1 and str1[i - m + 1] == "T":
                if not future[pi[-1]]:
                    return ""
                ok[i] = bytes(m - 1) + b"\1\0"
            elif forced[i] is not None:
                ok[i] = bytes(future[j] for j in go[forced[i]]) + b"\0"
            elif not future[0] or not can_reset:
                ok[i] = (
                    bytes(any(future[go[c][j]] for c in alphabet) for j in range(m))
                    + b"\0"
                )
        if not ok[0][0]:
            return ""
        word = []
        state = 0
        for i, c in enumerate(forced):
            for ch in c or alphabet:
                v = go[ch][state]
                if v == m:
                    if i < m - 1 or str1[i - m + 1] != "T":
                        continue
                    v = pi[-1]
                elif i >= m - 1 and str1[i - m + 1] == "T":
                    continue
                if ok[i + 1][v]:
                    word.append(ch)
                    state = v
                    break
        return "".join(word)
