class Solution:
    def medianSlidingWindow(self, nums, k):
        ordered = sorted(set(nums))
        size = len(ordered)
        rank = {x: i for i, x in enumerate(ordered, 1)}
        tree = [0] * (size + 1)
        step = 1 << (size.bit_length() - 1)

        def update(i, delta):
            while i <= size:
                tree[i] += delta
                i += i & -i

        def kth(want):
            bit = step
            at = 0
            while bit:
                nxt = at + bit
                if nxt <= size and tree[nxt] < want:
                    at = nxt
                    want -= tree[at]
                bit >>= 1
            return ordered[at]

        ans = []
        a, b = (k + 1) // 2, k // 2 + 1
        for i, x in enumerate(nums):
            update(rank[x], 1)
            if i >= k:
                update(rank[nums[i - k]], -1)
            if i >= k - 1:
                first = kth(a)
                ans.append(first if a == b else (first + kth(b)) / 2)
        return ans
