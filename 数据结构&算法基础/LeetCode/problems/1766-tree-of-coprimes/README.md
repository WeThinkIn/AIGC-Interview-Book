# 1766. 互质树

[力扣中国站原题](https://leetcode.cn/problems/tree-of-coprimes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

对树中每个节点找最近且节点值与它互质的严格祖先。

## 在根路径上保存每个值最近出现的位置

预先列出每种值可配对的互质值。用显式栈模拟深度优先遍历，进入节点前查询各互质值最近一次出现的深度和节点编号，离开节点时恢复旧记录。

## 为什么成立

每次查询时，记录只来自当前根路径上的严格祖先。同值只需保留最深的一个，因此在所有可配对值里选深度最大的记录就是所求。

## Python 3 实现

```python
from math import gcd


class Solution:
    def getCoprimes(self, nums, edges):
        n = len(nums)
        adj = [[] for _ in range(n)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        kinds = set(nums)
        ok = {x: [y for y in kinds if gcd(x, y) == 1] for x in kinds}
        near = [(-1, -1)] * 51
        ans = [-1] * n
        stack = [(0, -1, 0, None)]
        while stack:
            u, p, d, old = stack.pop()
            x = nums[u]
            if old is not None:
                near[x] = old
                continue
            ans[u] = max((near[y] for y in ok[x]), default=(-1, -1))[1]
            stack.append((u, p, d, near[x]))
            near[x] = (d, u)
            for v in adj[u]:
                if v != p:
                    stack.append((v, u, d + 1, None))
        return ans
```

时间为 O(nU+U² log U)，U=50，辅助空间为 O(n+U²)。

## 边界与验证

值一与自身互质，应先查询再写入。退出分支时要恢复同值祖先，长链用显式栈避免递归溢出。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
