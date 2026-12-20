from bisect import bisect_left, insort
from collections import defaultdict


class TweetCounts:
    def __init__(self):
        self.times = defaultdict(list)

    def recordTweet(self, tweetName, time):
        row = self.times[tweetName]
        if not row or time >= row[-1]:
            row.append(time)
        else:
            insort(row, time)

    def getTweetCountsPerFrequency(self, freq, tweetName, startTime, endTime):
        step = {"minute": 60, "hour": 3600, "day": 86400}[freq]
        row = self.times.get(tweetName, [])
        last = bisect_left(row, startTime)
        ans = []
        for start in range(startTime, endTime + 1, step):
            right = bisect_left(row, min(endTime + 1, start + step), lo=last)
            ans.append(right - last)
            last = right
        return ans
