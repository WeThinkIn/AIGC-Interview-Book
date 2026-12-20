# 355. 设计推特

[力扣中国站原题](https://leetcode.cn/problems/design-twitter/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/design-twitter/submissions/764146386/)已核对 22/22 个用例。运行时间 17 ms，击败 **48.10%**，内存 27.1 MB，击败 97.14%。 [查看同语言对比](../../官方判题.md)

实现发布、关注、取消关注和查询时间线，只返回最近十条可见消息。

## 保留每人最近十条并多路归并

用递增序号标记全局时间。每个用户保留最近十条消息，查询时对自己及所关注用户的逆序列表做多路归并，读满十条就停止。

## 为什么成立

某人的第十一条旧消息前已有十条更晚且同样可见的消息，因此不可能入选。各列表按时间降序，堆归并的每一步都返回尚未取出的最新消息。

## Python 3 实现

```python
from collections import defaultdict, deque
from heapq import merge
from itertools import islice


class Twitter:
    def __init__(self):
        self.follows = defaultdict(set)
        self.posts = defaultdict(lambda: deque(maxlen=10))
        self.clock = 0

    def postTweet(self, userId, tweetId):
        self.clock += 1
        self.posts[userId].appendleft((self.clock, tweetId))

    def getNewsFeed(self, userId):
        users = self.follows[userId] | {userId}
        rows = merge(*(self.posts[x] for x in users if x in self.posts), reverse=True)
        return [msg for _, msg in islice(rows, 10)]

    def follow(self, followerId, followeeId):
        self.follows[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.follows[followerId].discard(followeeId)
```

时间为 发帖与关注操作均摊 O(1)，查询 O(f+10 log(f+1))，辅助空间为 存储 O(10u+e)，单次查询 O(f+1)。

## 对照实现 · 合并每位作者最近十条动态后排序

每人保留十条带全局时序的动态，读取时将有效作者的最近动态合并后整体排序。u 是用户数，e 是关注关系数，f 是当前关注人数。

同一作者更早的动态前已有十条更新且同样可见的动态，因此不可能出现在前十条中。保留的候选覆盖全部可能答案。

时间为 发布、关注、取关均摊 O(1)，读取 O((f+1) log(f+2))，辅助空间为 持久存储 O(u+e)，读取额外 O(f+1)。大量关注者时主版的多路归并能减少排序工作。这版为候选数组留空间，便于运行库批量排序。

```python
from collections import defaultdict


class Twitter:
    def __init__(self):
        self.following = defaultdict(set)
        self.recent = defaultdict(list)
        self.clock = 0

    def postTweet(self, userId, tweetId):
        self.clock += 1
        posts = self.recent[userId]
        posts.append((self.clock, tweetId))
        if len(posts) > 10:
            posts.pop(0)

    def getNewsFeed(self, userId):
        feed = self.recent[userId].copy()
        posts = self.recent
        for user in self.following[userId]:
            if user in posts:
                feed.extend(posts[user])
        feed.sort(reverse=True)
        return [item for _, item in feed[:10]]

    def follow(self, followerId, followeeId):
        if followerId != followeeId:
            self.following[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.following[followerId].discard(followeeId)
```

## 边界与验证

f 表示关注人数，u 表示用户数，e 表示关注关系数。关注关系用集合去重，取消不存在的关系也可安全处理。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 哈希表 · 链表 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
