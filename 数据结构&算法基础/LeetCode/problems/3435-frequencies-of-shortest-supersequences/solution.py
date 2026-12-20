class Solution:
    def supersequences(self, words):
        chars = sorted(set("".join(words)))
        pos = {c: i for i, c in enumerate(chars)}
        n = len(chars)
        pred = [0] * n
        for a, b in words:
            pred[pos[b]] |= 1 << pos[a]
        valid = bytearray(1 << n)
        valid[0] = 1
        best = 0
        sets = [0]
        for mask in range(1, 1 << n):
            rest = mask
            while rest:
                bit = rest & -rest
                rest -= bit
                if not pred[bit.bit_length() - 1] & mask:
                    valid[mask] = valid[mask ^ bit]
                    break
            if valid[mask]:
                size = mask.bit_count()
                if size > best:
                    best, sets = size, [mask]
                elif size == best:
                    sets.append(mask)
        answer = []
        for mask in sets:
            counts = [0] * 26
            for i, c in enumerate(chars):
                counts[ord(c) - 97] = 1 if mask >> i & 1 else 2
            answer.append(counts)
        return answer
