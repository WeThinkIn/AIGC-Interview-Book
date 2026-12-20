# 355. 设计推特

中等 · 算法 · [原题](https://leetcode.cn/problems/design-twitter/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../354/README.md) · [下一题](../356/README.md)

实现发布、关注、取消关注和查询时间线，只返回最近十条可见消息。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/design-twitter/submissions/764045751/) | 22/22 | 35 ms | 12.26% | 27.3 MB | 92.45% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/design-twitter/submissions/764146386/) | 22/22 | 17 ms | 48.10% | 27.1 MB | 97.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保留每人最近十条并多路归并

用递增序号标记全局时间。每个用户保留最近十条消息，查询时对自己及所关注用户的逆序列表做多路归并，读满十条就停止。

### 为什么成立

某人的第十一条旧消息前已有十条更晚且同样可见的消息，因此不可能入选。各列表按时间降序，堆归并的每一步都返回尚未取出的最新消息。

时间复杂度为 `发帖与关注操作均摊 O(1)，查询 O(f+10 log(f+1))`，辅助空间为 `存储 O(10u+e)，单次查询 O(f+1)`。

### 边界条件

f 表示关注人数，u 表示用户数，e 表示关注关系数。关注关系用集合去重，取消不存在的关系也可安全处理。

### Python 3 · 基础解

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

## 合并每位作者最近十条动态后排序

每人保留十条带全局时序的动态，读取时将有效作者的最近动态合并后整体排序。u 是用户数，e 是关注关系数，f 是当前关注人数。

同一作者更早的动态前已有十条更新且同样可见的动态，因此不可能出现在前十条中。保留的候选覆盖全部可能答案。

时间为 发布、关注、取关均摊 O(1)，读取 O((f+1) log(f+2))，辅助空间为 持久存储 O(u+e)，读取额外 O(f+1)。大量关注者时主版的多路归并能减少排序工作。这版为候选数组留空间，便于运行库批量排序。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

每个作者只保留最近十条消息，再早的消息前面已经有十条更新的同作者消息。查询时用容量为十的最小堆筛选自己和关注对象的消息。关注人数为 F 时查询 O(F+1)，发文和关注操作期望 O(1)，空间与用户及关注关系总数成正比。

### C++

```cpp
class Twitter {
    using Post = pair<int, int>;
    unordered_map<int, deque<Post>> posts;
    unordered_map<int, unordered_set<int>> follows;
    int tick = 0;

public:
    void postTweet(int userId, int tweetId) {
        auto& q = posts[userId];
        q.emplace_front(++tick, tweetId);
        if (q.size() > 10) q.pop_back();
    }
    vector<int> getNewsFeed(int userId) {
        priority_queue<Post, vector<Post>, greater<Post>> top;
        auto take = [&](int u) {
            auto it = posts.find(u);
            if (it == posts.end()) return;
            for (auto& x : it->second) {
                if (top.size() == 10) {
                    if (x.first < top.top().first) break;
                    top.pop();
                }
                top.push(x);
            }
        };
        take(userId);
        for (int u : follows[userId])
            take(u);
        vector<int> ans(top.size());
        while (!top.empty()) {
            ans[top.size() - 1] = top.top().second;
            top.pop();
        }
        return ans;
    }
    void follow(int a, int b) {
        if (a != b) follows[a].insert(b);
    }
    void unfollow(int a, int b) {
        follows[a].erase(b);
    }
};
```

### Java

```java
class Twitter {
    private final Map<Integer, Deque<int[]>> posts = new HashMap<>();
    private final Map<Integer, Set<Integer>> follows = new HashMap<>();
    private int tick;
    public void postTweet(int userId, int tweetId) {
        var q = posts.computeIfAbsent(userId, x -> new ArrayDeque<>());
        q.addFirst(new int[] {++tick, tweetId});
        if (q.size() > 10) q.removeLast();
    }
    private void take(int u, PriorityQueue<int[]> top) {
        var q = posts.get(u);
        if (q == null) return;
        for (var x : q) {
            if (top.size() == 10) {
                if (x[0] < top.peek()[0]) break;
                top.remove();
            }
            top.add(x);
        }
    }
    public List<Integer> getNewsFeed(int userId) {
        var top = new PriorityQueue<int[]>((a, b) -> Integer.compare(a[0], b[0]));
        take(userId, top);
        for (int u : follows.getOrDefault(userId, Collections.emptySet()))
            take(u, top);
        List<Integer> ans = new ArrayList<>();
        while (!top.isEmpty())
            ans.add(top.remove()[1]);
        Collections.reverse(ans);
        return ans;
    }
    public void follow(int a, int b) {
        if (a != b) follows.computeIfAbsent(a, x -> new HashSet<>()).add(b);
    }
    public void unfollow(int a, int b) {
        if (follows.containsKey(a)) follows.get(a).remove(b);
    }
}
```

## 本地复核

基础解 通过 1 + 75 组、对照解 通过 1 + 75 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
