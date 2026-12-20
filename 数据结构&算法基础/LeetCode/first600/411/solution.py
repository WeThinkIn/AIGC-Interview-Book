class Solution:
    def minAbbreviation(self, target, dictionary):
        n = len(target)
        diff = set()
        for w in dictionary:
            if len(w) == n:
                diff.add(sum(1 << i for i, c in enumerate(w) if c != target[i]))
        if not diff:
            return str(n)
        patterns = sorted(diff, key=int.bit_count)
        allbits = (1 << n) - 1
        best = n
        keep = allbits
        seen = set()

        def visit(mask):
            nonlocal keep, best
            if mask in seen:
                return
            seen.add(mask)
            gap = allbits ^ mask
            cost = mask.bit_count() + (gap & ~(gap << 1)).bit_count()
            if cost >= best:
                return
            for d in patterns:
                if not d & mask:
                    while d:
                        bit = d & -d
                        visit(mask | bit)
                        d -= bit
                    return
            best, keep = cost, mask

        visit(0)
        out = []
        cnt = 0
        for i, c in enumerate(target):
            if keep >> i & 1:
                if cnt:
                    out.append(str(cnt))
                cnt = 0
                out.append(c)
            else:
                cnt += 1
        if cnt:
            out.append(str(cnt))
        return "".join(out)
