class Solution:
    def edgeScore(self, edges):
        scores = [0] * len(edges)
        for i, v in enumerate(edges):
            scores[v] += i
        return scores.index(max(scores))
