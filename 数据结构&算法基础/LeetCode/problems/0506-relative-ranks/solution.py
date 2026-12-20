class Solution:
    def findRelativeRanks(self, score):
        out = [""] * len(score)
        medals = ("Gold Medal", "Silver Medal", "Bronze Medal")
        for rank, i in enumerate(
            sorted(range(len(score)), key=score.__getitem__, reverse=True)
        ):
            out[i] = medals[rank] if rank < 3 else str(rank + 1)
        return out
