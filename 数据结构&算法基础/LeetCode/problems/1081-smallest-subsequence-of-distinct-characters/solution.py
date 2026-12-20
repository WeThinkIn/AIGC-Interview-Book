class Solution:
    def smallestSubsequence(self, s):
        last = {c: i for i, c in enumerate(s)}
        seen = set()
        ans = []
        for i, c in enumerate(s):
            if c in seen:
                continue
            while ans and ans[-1] > c and last[ans[-1]] > i:
                seen.remove(ans.pop())
            ans.append(c)
            seen.add(c)
        return "".join(ans)
