# LCP 05. 发 LeetCoin

[力扣中国站原题](https://leetcode.cn/problems/coin-bonus/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

支持给单个成员或整个下属团队增加奖励，并查询某个团队的累计奖励。

## 深度优先序与两棵树状数组

按深度优先的进入次序编号，离开节点时记录团队的右端点。在差分数组上维护差值及其乘以下标减一的加权值，就可以对任意区间增加奖励并查询区间和。

## 为什么成立

子树在深度优先序中连续。位置 i 的差分量会在前 x 个值中出现 x−i+1 次，因此前缀和等于 x 乘差分前缀和减去加权前缀和。

## Python 3 实现

```python
class Solution:
    def bonus(self, n, leadership, operations):
        children = [[] for _ in range(n + 1)]
        for u, v in leadership:
            children[u].append(v)
        tin = [0] * (n + 1)
        tout = [0] * (n + 1)
        stack = [1]
        timer = 0
        while stack:
            v = stack.pop()
            if v < 0:
                tout[-v] = timer
            else:
                timer += 1
                tin[v] = timer
                stack.append(-v)
                stack.extend(children[v])
        base = [0] * (n + 1)
        weighted = [0] * (n + 1)

        def add(i, v):
            factor = (i - 1) * v
            while i <= n:
                base[i] += v
                weighted[i] += factor
                i += i & -i

        def prefix(i):
            pos = i
            total = 0
            while i:
                total += pos * base[i] - weighted[i]
                i -= i & -i
            return total

        ans = []
        for op in operations:
            kind, u = op[:2]
            l, r = tin[u], tout[u]
            if kind == 3:
                ans.append((prefix(r) - prefix(l - 1)) % 1000000007)
            else:
                if kind == 1:
                    r = l
                add(l, op[2])
                add(r + 1, -op[2])
        return ans
```

时间为 O(n+q log n)，q 为操作数，辅助空间为 O(n)。

## 边界与验证

负责人编号为一。用显式栈处理长链，单人操作令区间左右端点相同，查询结果按要求取模。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
