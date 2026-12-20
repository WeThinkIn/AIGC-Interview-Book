class Solution:
    def reconstructQueue(self, people):
        n = len(people)
        people.sort(key=lambda p: (p[0], -p[1]))
        bit = [i & -i for i in range(n + 1)]
        out = [None] * n
        highest = 1 << (n.bit_length() - 1)
        for person in people:
            k = person[1] + 1
            pos = 0
            step = highest
            while step:
                nxt = pos + step
                if nxt <= n and bit[nxt] < k:
                    k -= bit[nxt]
                    pos = nxt
                step >>= 1
            out[pos] = person
            pos += 1
            while pos <= n:
                bit[pos] -= 1
                pos += pos & -pos
        return out
