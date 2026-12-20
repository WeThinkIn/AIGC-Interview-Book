class Solution:
    def guardCastle(self, grid: list[str]) -> int:
        inf = 10**9
        result = inf
        for portal in (1, 2):
            choices = {"S": (1,), "C": (2,), "#": (0,), "P": (portal,), ".": (0, 1, 2)}
            dp = {(0, 0): 0}
            for a, b in zip(*grid):
                nxt = {}
                for x in choices[a]:
                    for y in choices[b]:
                        if x * y == 2:
                            continue
                        cost = (x == 0 and a == ".") + (y == 0 and b == ".")
                        minimum = inf
                        for (u, v), old in dp.items():
                            if x * u != 2 and y * v != 2 and old + cost < minimum:
                                minimum = old + cost
                        if minimum < inf:
                            nxt[x, y] = minimum
                dp = nxt
                if not dp:
                    break
            if dp:
                result = min(result, min(dp.values()))
        return -1 if result == inf else result
