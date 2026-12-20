class Solution:
    def oddEvenJumps(self, arr):
        n = len(arr)

        def targets(order):
            ans = [n] * n
            stack = []
            for j in order:
                while stack and stack[-1] < j:
                    ans[stack.pop()] = j
                stack.append(j)
            return ans

        up = targets(sorted(range(n), key=arr.__getitem__))
        down = targets(sorted(range(n), key=arr.__getitem__, reverse=True))
        odd = bytearray(n + 1)
        even = bytearray(n + 1)
        odd[n - 1] = even[n - 1] = 1
        for i in range(n - 2, -1, -1):
            odd[i] = even[up[i]]
            even[i] = odd[down[i]]
        return sum(odd)
