class Solution:
    def minimumDistance(self, word):
        keys = [ord(x) - 65 for x in word]
        dist = [
            [abs(i // 6 - j // 6) + abs(i % 6 - j % 6) for j in range(26)]
            for i in range(26)
        ]
        saved = [0] * 26
        total = 0
        for a, b in zip(keys, keys[1:]):
            cost = dist[a][b]
            total += cost
            saved[a] = max(saved[a], cost + max(x - y for x, y in zip(saved, dist[b])))
        return total - max(saved)
