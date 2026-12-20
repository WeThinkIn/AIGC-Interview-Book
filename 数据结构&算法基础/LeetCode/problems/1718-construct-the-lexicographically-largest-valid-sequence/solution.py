class Solution:
    def constructDistancedSequence(self, n):
        length = 2 * n - 1
        out = [0] * length

        def dfs(i, free):
            while i < length and out[i]:
                i += 1
            if i == length:
                return True
            options = free
            while options:
                x = options.bit_length() - 1
                bit = 1 << x
                options -= bit
                j = i + x if x > 1 else i
                if j < length and not out[j]:
                    out[i] = out[j] = x
                    if dfs(i + 1, free ^ bit):
                        return True
                    out[i] = out[j] = 0
            return False

        dfs(0, (1 << (n + 1)) - 2)
        return out
