class Solution:
    def removeDuplicateLetters(self, s):
        last = {c: i for i, c in enumerate(s)}
        seen = set()
        out = []
        for i, c in enumerate(s):
            if c in seen:
                continue
            while out and out[-1] > c and last[out[-1]] > i:
                seen.remove(out.pop())
            out.append(c)
            seen.add(c)
        return "".join(out)
