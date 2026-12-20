# 1311. 获取你好友已观看的视频

[力扣中国站原题](https://leetcode.cn/problems/get-watched-videos-by-your-friends/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

对距离恰为 level 的好友看过的视频按频率升序排列，同频按片名排序。

## 按最短社交距离分层后统计视频

每轮扩展一层好友并去掉已访问者。达到指定层时才汇总观看记录。

## 为什么成立

广度优先搜索首次发现好友时的层数就是最短距离。同层用集合去重，避免多条路径使同一人的记录重复计入。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def watchedVideosByFriends(self, watchedVideos, friends, id, level):
        seen = {id}
        layer = {id}
        for _ in range(level):
            layer = {j for i in layer for j in friends[i]} - seen
            seen.update(layer)
            if not layer:
                return []
        freq = Counter(v for i in layer for v in watchedVideos[i])
        return sorted(freq, key=lambda v: (freq[v], v))
```

时间为 O(n+e+v+u log u)，v 为目标层观看记录总数，u 为不同片名数，辅助空间为 O(n+u)。

## 边界与验证

中途没有新好友时，更远层也为空。不同好友看过同一视频时需要分别计数。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
