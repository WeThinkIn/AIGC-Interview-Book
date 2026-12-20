class Solution:
    def distinctEchoSubstrings(self, text):
        n = len(text)
        rank = list(text)
        width = 1
        answer = 0
        for half in range(1, n // 2 + 1):
            if half == 2 * width:
                ids = {}
                rank = [
                    ids.setdefault(pair, len(ids)) for pair in zip(rank, rank[width:])
                ]
                width *= 2
            gap = half - width
            seen = set()
            for i in range(n - 2 * half + 1):
                j = i + half
                if rank[i] == rank[j] and rank[i + gap] == rank[j + gap]:
                    seen.add((rank[i], rank[i + gap]))
            answer += len(seen)
        return answer
