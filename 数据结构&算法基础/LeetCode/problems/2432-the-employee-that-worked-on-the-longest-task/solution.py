class Solution:
    def hardestWorker(self, n, logs):
        last = 0
        longest = 0
        winner = n
        for worker, end in logs:
            time = end - last
            if time > longest or time == longest and worker < winner:
                longest = time
                winner = worker
            last = end
        return winner
