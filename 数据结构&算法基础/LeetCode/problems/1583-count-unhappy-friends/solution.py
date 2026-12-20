class Solution:
    def unhappyFriends(self, n, preferences, pairs):
        partner = [0] * n
        better = [set() for _ in range(n)]
        for a, b in pairs:
            partner[a] = b
            partner[b] = a
        for i, row in enumerate(preferences):
            for x in row:
                if x == partner[i]:
                    break
                better[i].add(x)
        return sum(any(i in better[j] for j in better[i]) for i in range(n))
