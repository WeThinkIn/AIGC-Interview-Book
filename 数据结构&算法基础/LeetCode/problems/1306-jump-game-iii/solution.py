class Solution:
    def canReach(self, arr, start):
        seen = bytearray(len(arr))
        stack = [start]
        seen[start] = 1
        while stack:
            i = stack.pop()
            step = arr[i]
            if not step:
                return True
            for j in (i - step, i + step):
                if 0 <= j < len(arr) and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
        return False
