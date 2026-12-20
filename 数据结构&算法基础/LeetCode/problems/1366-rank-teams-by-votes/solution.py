class Solution:
    def rankTeams(self, votes):
        counts = {c: [0] * len(votes[0]) for c in votes[0]}
        for vote in votes:
            for i, c in enumerate(vote):
                counts[c][i] -= 1
        return "".join(sorted(counts, key=lambda c: (counts[c], c)))
