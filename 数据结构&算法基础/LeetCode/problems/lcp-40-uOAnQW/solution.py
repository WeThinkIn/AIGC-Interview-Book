class Solution:
    def maximumScore(self, cards, cnt):
        high = max(cards)
        freq = [0] * (high + 1)
        for x in cards:
            freq[x] += 1
        score = 0
        minimum = [10**9, 10**9]
        for x in range(high, 0, -1):
            if not freq[x]:
                continue
            take = min(cnt, freq[x])
            score += take * x
            cnt -= take
            freq[x] -= take
            minimum[x & 1] = x
            if not cnt:
                break
        if score % 2 == 0:
            return score
        answer = 0
        for x in range(high, 0, -1):
            if freq[x]:
                answer = max(answer, score + x - minimum[1 - (x & 1)])
        return answer
