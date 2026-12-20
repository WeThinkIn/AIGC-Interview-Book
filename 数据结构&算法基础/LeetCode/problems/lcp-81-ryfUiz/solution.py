class Solution:
    def getNandResult(self, k, arr, operations):
        mask = (1 << k) - 1
        size = 1 << (len(arr) - 1).bit_length()
        zero = [0] * (size * 2)
        one = [mask] * (size * 2)

        def pull(i):
            a = i * 2
            b = a + 1
            toggle = zero[b] ^ one[b]
            zero[i] = zero[b] ^ (zero[a] & toggle)
            one[i] = zero[b] ^ (one[a] & toggle)

        for i, x in enumerate(arr, size):
            zero[i], one[i] = mask, mask ^ x
        for i in range(size - 1, 0, -1):
            pull(i)
        ans = 0
        for op, x, y in operations:
            if not op:
                pos = size + x
                one[pos] = mask ^ y
                pos >>= 1
                while pos:
                    pull(pos)
                    pos >>= 1
            else:
                a, b = zero[1], one[1]
                value = a ^ (y & (a ^ b))
                if x % 2 == 0:
                    value = a ^ (value & (a ^ b))
                ans ^= value
        return ans
