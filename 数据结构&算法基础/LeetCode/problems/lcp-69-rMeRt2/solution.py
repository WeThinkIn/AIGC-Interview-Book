from collections import Counter


class Solution:
    def Leetcode(self, words):
        target = Counter("helloleetcode")
        unit = {ch: 1 << (4 * i) for i, ch in enumerate(target)}
        wanted = sum(unit[c] * v for c, v in target.items())
        offset = sum((7 - v) * unit[c] for c, v in target.items())
        high = sum(8 * u for u in unit.values())
        inf = 10**9
        dp = {0: 0}

        for word in words:
            length = len(word)
            states = [None] * (1 << length)
            states[0] = (0, 0)
            choices = {0: 0}
            for mask, item in enumerate(states):
                if item is None:
                    continue
                code, cost = item
                if cost < choices.get(code, inf):
                    choices[code] = cost
                rest = length - mask.bit_count()
                for i, ch in enumerate(word):
                    bit = 1 << i
                    if mask & bit or ch not in unit:
                        continue
                    new = code + unit[ch]
                    if (new + offset) & high:
                        continue
                    left = i - (mask & (bit - 1)).bit_count()
                    value = cost + left * (rest - left - 1)
                    end = mask | bit
                    if states[end] is None or value < states[end][1]:
                        states[end] = (new, value)

            nxt = dp.copy()
            del choices[0]
            for add, extra in choices.items():
                for code, cost in dp.items():
                    new = code + add
                    if not (new + offset) & high and cost + extra < nxt.get(new, inf):
                        nxt[new] = cost + extra
            dp = nxt
            if dp.get(wanted) == 0:
                return 0
        return dp.get(wanted, -1)
