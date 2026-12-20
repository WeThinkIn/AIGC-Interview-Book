# 355. 设计推特

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/355/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用堆按需弹出每个作者的最新动态

每个作者仅保留最近十条。查询时先将每个可见作者的最新记录放入堆，弹出一条后才补入该作者的上一条。更早的第十一条不可能挤进全局前十。若关注 f 人，查询时间 O(f+10 log(f+2))，查询辅助空间 O(f+1)，发布、关注和取消关注均为期望 O(1)。

该 Python 3 版本已通过 1 组公开样例和 75 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from collections import defaultdict, deque
from heapq import heapify, heappop, heappush


class Twitter:
    def __init__(self):
        self.clock = 0
        self.posts = defaultdict(lambda: deque(maxlen=10))
        self.follows = defaultdict(set)

    def postTweet(self, userId, tweetId):
        self.clock -= 1
        self.posts[userId].append((self.clock, tweetId))

    def getNewsFeed(self, userId):
        posts = self.posts
        heap = [
            (posts[u][-1][0], u, len(posts[u]) - 1)
            for u in self.follows[userId] | {userId}
            if u in posts
        ]
        heapify(heap)
        result = []
        while heap and len(result) < 10:
            stamp, u, i = heappop(heap)
            records = posts[u]
            result.append(records[i][1])
            if i:
                heappush(heap, (records[i - 1][0], u, i - 1))
        return result

    def follow(self, followerId, followeeId):
        self.follows[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.follows[followerId].discard(followeeId)
```
