# 2076. 处理含限制条件的好友请求

[力扣中国站原题](https://leetcode.cn/problems/process-restricted-friend-requests/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

按顺序接受或拒绝好友请求，使任意受限两人都不能通过好友链连通。

## 按连通块维护成员和禁止连接的原始用户集合

并查集为每个连通块保存原始成员和所有成员不能连接的用户集合。合并前检查一块的禁止集合与另一块成员是否相交，若无冲突则按块大小合并。

## 为什么成立

此前每个连通块内部均已合法，本次新增的可达关系仅出现在两块之间。两集合相交恰好意味着有跨块限制被违反。保存原始编号就无需在其他块中改写代表元。

## Python 3 实现

```python
class Solution:
    def friendRequests(self, n, restrictions, requests):
        parent = list(range(n))
        members = [{i} for i in range(n)]
        banned = [set() for _ in range(n)]
        for x, y in restrictions:
            banned[x].add(y)
            banned[y].add(x)

        def find(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = []
        for a, b in requests:
            x, y = find(a), find(b)
            if x == y:
                ans.append(True)
                continue
            if len(members[x]) < len(members[y]):
                x, y = y, x
            if not banned[x].isdisjoint(members[y]):
                ans.append(False)
                continue
            ans.append(True)
            parent[y] = x
            members[x].update(members[y])
            banned[x].update(banned[y])
            members[y].clear()
            banned[y].clear()
        return ans
```

时间为 O((n+r) log(n+1)+qn) 期望，r 为限制数，q 为请求数，辅助空间为 O(n+r)。

## 边界与验证

已属于同一连通块的请求可以接受。被拒绝时保持原分组不动。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
