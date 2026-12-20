class Solution:
    def maxProfitAssignment(self, difficulty, profit, worker):
        jobs = sorted(zip(difficulty, profit))
        best = answer = i = 0
        for skill in sorted(worker):
            while i < len(jobs) and jobs[i][0] <= skill:
                best = max(best, jobs[i][1])
                i += 1
            answer += best
        return answer
