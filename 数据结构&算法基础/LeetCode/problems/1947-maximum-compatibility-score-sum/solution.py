class Solution:
    def maxCompatibilitySum(self, students, mentors):
        m = len(students)
        scores = [
            [sum(x == y for x, y in zip(s, t)) for t in mentors] for s in students
        ]
        dp = [0] * (1 << m)
        for mask in range(1, 1 << m):
            row = scores[mask.bit_count() - 1]
            dp[mask] = max(
                dp[mask ^ (1 << j)] + row[j] for j in range(m) if mask >> j & 1
            )
        return dp[-1]
