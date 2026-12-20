class Solution:
    def maxProduct(self, words):
        sizes = {}
        for word in words:
            bits = 0
            for ch in set(word):
                bits |= 1 << (ord(ch) - 97)
            if len(word) > sizes.get(bits, 0):
                sizes[bits] = len(word)
        items = sorted(((v, k) for k, v in sizes.items()), reverse=True)
        best = 0
        for i, (length, x) in enumerate(items):
            if length * length <= best:
                break
            for j in range(i + 1, len(items)):
                width, y = items[j]
                if length * width <= best:
                    break
                if not x & y:
                    best = length * width
                    break
        return best
