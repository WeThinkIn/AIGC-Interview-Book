from collections import defaultdict, deque


class Solution:
    def minMovesToMakePalindrome(self, s):
        n = len(s)
        positions = defaultdict(deque)
        for i, ch in enumerate(s):
            positions[ch].append(i)
        target = [-1] * n
        left = 0
        for i, ch in enumerate(s):
            if target[i] >= 0:
                continue
            group = positions[ch]
            group.popleft()
            if group:
                j = group.pop()
                target[i] = left
                target[j] = n - 1 - left
                left += 1
            else:
                target[i] = n // 2
        bit = [0] * (n + 1)
        ans = 0
        for x in reversed(target):
            i = x
            while i:
                ans += bit[i]
                i -= i & -i
            i = x + 1
            while i <= n:
                bit[i] += 1
                i += i & -i
        return ans
