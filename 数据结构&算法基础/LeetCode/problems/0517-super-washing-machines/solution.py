class Solution:
    def findMinMoves(self, machines):
        avg, r = divmod(sum(machines), len(machines))
        if r:
            return -1
        flow = answer = 0
        for count in machines:
            extra = count - avg
            flow += extra
            answer = max(answer, abs(flow), extra)
        return answer
