# 2049. 统计最高分的节点数目

[力扣中国站原题](https://leetcode.cn/problems/count-nodes-with-the-highest-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

删除二叉树中任意一点并将剩余非空连通块大小相乘，求最高得分的节点数。

## 按后序统计删除节点后各连通块的大小

从根生成父先于子的遍历序，再逆序求出各子树大小。当前点的得分乘上每棵孩子子树的大小，再乘以存在的父侧剩余部分。

## 为什么成立

树上任意两点间路径唯一，删除一个点后，经过它的各条分支彼此断开。各孩子子树和整棵树减去当前子树恰好分割其他节点，因此乘积就是得分。

## Python 3 实现

```python
class Solution:
    def countHighestScoreNodes(self, parents):
        n = len(parents)
        children = [[] for _ in parents]
        for i in range(1, n):
            children[parents[i]].append(i)
        order = [0]
        for u in order:
            order.extend(children[u])
        size = [1] * n
        best = count = 0
        for u in reversed(order):
            score = 1
            for v in children[u]:
                size[u] += size[v]
                score *= size[v]
            if size[u] < n:
                score *= n - size[u]
            if score > best:
                best, count = score, 1
            elif score == best:
                count += 1
        return count
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

根没有父侧分量，不能乘零。长链用迭代遍历，不依赖递归深度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
