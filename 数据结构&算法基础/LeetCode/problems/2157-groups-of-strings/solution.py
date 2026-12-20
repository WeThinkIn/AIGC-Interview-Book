class Solution:
    def groupStrings(self, words):
        n = len(words)
        parent = list(range(n))
        size = [1] * n

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owner = {}
        groups = n
        for i, w in enumerate(words):
            mask = 0
            for ch in w:
                mask |= 1 << (ord(ch) - 97)
            bits = mask
            key = mask
            while True:
                idx = owner.setdefault(key, i)
                if idx != i:
                    a, b = root(i), root(idx)
                    if a != b:
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
                        groups -= 1
                if not bits:
                    break
                bit = bits & -bits
                key = mask ^ bit
                bits -= bit
        return [groups, max(size)]
