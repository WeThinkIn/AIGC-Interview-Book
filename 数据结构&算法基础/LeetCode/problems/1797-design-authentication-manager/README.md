# 1797. 设计一个验证系统

[力扣中国站原题](https://leetcode.cn/problems/design-authentication-manager/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

在严格递增的时刻维护固定有效期的编号记录，支持新增、更新尚未过期的记录以及统计当前有效数量。

## 按到期时间保持有序的记录表

用有序字典按到期顺序保存记录。每次先弹出开头所有已经到期的项。新增和有效更新都在当前时刻重新开始计时，放到末尾。

## 为什么成立

所有记录有效期相同，操作时间又严格递增，所以每次新产生的截止时刻都晚于旧记录。每条移出记录只会被清理一次，k 是同时存在的有效记录数。

## Python 3 实现

```python
from collections import OrderedDict


class AuthenticationManager:
    def __init__(self, timeToLive):
        self.ttl = timeToLive
        self.deadlines = OrderedDict()

    def _prune(self, now):
        while self.deadlines and next(iter(self.deadlines.values())) <= now:
            self.deadlines.popitem(last=False)

    def generate(self, tokenId, currentTime):
        self._prune(currentTime)
        self.deadlines[tokenId] = currentTime + self.ttl

    def renew(self, tokenId, currentTime):
        self._prune(currentTime)
        if tokenId in self.deadlines:
            self.deadlines[tokenId] = currentTime + self.ttl
            self.deadlines.move_to_end(tokenId)

    def countUnexpiredTokens(self, currentTime):
        self._prune(currentTime)
        return len(self.deadlines)
```

时间为 每次操作期望摊还 O(1)，辅助空间为 O(k)。

## 边界与验证

在截止时刻先判定过期，再执行本次操作。更新字典中的值不会自动移动位置，需要显式移到末尾。

本地通过 1 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
