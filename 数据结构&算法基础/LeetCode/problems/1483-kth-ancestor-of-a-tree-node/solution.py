class TreeAncestor:
    def __init__(self, n, parent):
        self.up = [parent]
        for _ in range(1, n.bit_length()):
            old = self.up[-1]
            self.up.append([old[p] if p >= 0 else -1 for p in old])

    def getKthAncestor(self, node, k):
        while k and node != -1:
            low = k & -k
            level = low.bit_length() - 1
            if level >= len(self.up):
                return -1
            node = self.up[level][node]
            k -= low
        return node
