class Solution:
    def magicalString(self, n):
        if n <= 3:
            return 1
        seq = bytearray([1, 2, 2])
        i = 2
        value = 1
        while len(seq) < n:
            seq.append(value)
            if seq[i] == 2:
                seq.append(value)
            value = 3 - value
            i += 1
        return seq.count(1, 0, n)
