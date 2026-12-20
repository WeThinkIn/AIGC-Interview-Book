# 1938. 查询最大基因差

[力扣中国站原题](https://leetcode.cn/problems/maximum-genetic-difference-query/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每个查询给出树节点和一个数，求它与该点到根路径上任一节点编号的最大异或值。

## 用完全二叉树维护根路径上的编号前缀

将编号按二进制顺序放在完全二叉树的叶子上。原树深度优先遍历时进节点加一，出节点减一。沿二叉树从高位走到低位，优先进入与查询位相反且计数为正的子树。

## 为什么成立

当前有计数的叶子恰好是根路径上含自身的编号。两种选择在更高位相同时，异或当前位为一的收益比全部低位还大，所以逐层优先选择相反位最优。

## Python 3 实现

```python
class Solution:
    def maxGeneticDifference(self, parents, queries):
        n = len(parents)
        children = [[] for _ in range(n)]
        by_node = [[] for _ in range(n)]
        for i, p in enumerate(parents):
            if p < 0:
                root = i
            else:
                children[p].append(i)
        for j, (i, x) in enumerate(queries):
            by_node[i].append((j, x))
        base = 1 << (n - 1).bit_length()
        cnt = [0] * (base * 2)
        ans = [0] * len(queries)
        stack = [root]
        while stack:
            i = stack.pop()
            sign = 1
            if i < 0:
                i = ~i
                sign = -1
            p = base + i
            while p:
                cnt[p] += sign
                p //= 2
            if sign < 0:
                continue
            for j, x in by_node[i]:
                p, bit = 1, base >> 1
                while bit:
                    child = 2 * p + (not x & bit)
                    p = child if cnt[child] else child ^ 1
                    bit >>= 1
                ans[j] = x ^ (p - base)
            stack.append(~i)
            stack.extend(children[i])
        return ans
```

时间为 O((n+q) log(n+1))，辅助空间为 O(n+q)。

## 边界与验证

编号位宽以上的查询位对所有候选相同，最终用完整查询数异或叶子编号即可保留。显式栈可处理长链。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 深度优先搜索 · 字典树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
