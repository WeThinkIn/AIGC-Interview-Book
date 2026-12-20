class Solution:
    def findSmallestSetOfVertices(self, n, edges):
        incoming = bytearray(n)
        for x, y in edges:
            incoming[y] = 1
        return [i for i, x in enumerate(incoming) if not x]
