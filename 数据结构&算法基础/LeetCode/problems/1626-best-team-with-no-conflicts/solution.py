class Solution:
    def bestTeamScore(self, scores, ages):
        tree = [0] * (max(ages) + 1)
        best = 0
        for score, age in sorted(zip(scores, ages)):
            x = age
            prior = 0
            while x:
                prior = max(prior, tree[x])
                x -= x & -x
            val = prior + score
            best = max(best, val)
            x = age
            while x < len(tree):
                if tree[x] < val:
                    tree[x] = val
                x += x & -x
        return best
