from heapq import heappush, heappop


class Solution:
    def smallestChair(self, times, targetFriend):
        deadline = times[targetFriend][0]
        chairs = []
        busy = []
        next_id = 0
        for arrive, leave in sorted(t for t in times if t[0] <= deadline):
            while busy and busy[0][0] <= arrive:
                heappush(chairs, heappop(busy)[1])
            if chairs:
                seat = heappop(chairs)
            else:
                seat = next_id
                next_id += 1
            if arrive == deadline:
                return seat
            heappush(busy, (leave, seat))
