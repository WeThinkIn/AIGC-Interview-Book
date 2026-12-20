class Solution:
    def videoStitching(self, clips, time):
        reach = [0] * time
        for x, y in clips:
            if x < time:
                reach[x] = max(reach[x], y)
        end = far = used = 0
        for t in range(time):
            far = max(far, reach[t])
            if t == end:
                if far <= t:
                    return -1
                end = far
                used += 1
                if end >= time:
                    break
        return used
