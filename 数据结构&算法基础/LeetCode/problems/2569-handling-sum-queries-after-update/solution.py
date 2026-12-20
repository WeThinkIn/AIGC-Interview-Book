class Solution:
    def handleQuery(self, nums1, nums2, queries):
        bits = int(bytes(x + 48 for x in nums1), 2)
        n = len(nums1)
        ans = []
        total = sum(nums2)
        ones = bits.bit_count()
        for op, x, y in queries:
            if op == 1:
                bits ^= ((1 << (y - x + 1)) - 1) << (n - 1 - y)
                ones = None
            elif op == 2:
                if ones is None:
                    ones = bits.bit_count()
                total += x * ones
            else:
                ans.append(total)
        return ans
