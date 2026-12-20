class Solution:
    def goodSubtreeSum(self, vals, par):
        children = [[] for _ in vals]
        for v in range(1, len(vals)):
            children[par[v]].append(v)
        order = [0]
        for i in order:
            order.extend(children[i])
        tables = [None] * len(vals)
        result = 0
        for u in reversed(order):
            best = {0: 0}
            mask = 0
            for c in str(vals[u]):
                bit = 1 << int(c)
                if mask & bit:
                    break
                mask |= bit
            else:
                best[mask] = vals[u]
            for v in children[u]:
                other = tables[v]
                tables[v] = None
                if len(other) > len(best):
                    best, other = other, best
                after = best.copy()
                for a, x in other.items():
                    if not a:
                        continue
                    for b, y in best.items():
                        if not a & b and x + y > after.get(a | b, -1):
                            after[a | b] = x + y
                best = after
            tables[u] = best
            result += max(best.values())
        return result % 1_000_000_007
