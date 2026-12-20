# 1161. 最大层内元素和

[力扣中国站原题](https://leetcode.cn/problems/maximum-level-sum-of-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

求二叉树中节点值总和最大的层号，有多个答案时返回最小层号。

## 按层累加并保留第一次最大值

从根开始逐层访问，单独汇总当前层的值，并把下一层孩子加入新队列。只有当前总和严格超过历史最佳才更新层号。

## 为什么成立

每个节点恰进入对应深度的队列一次。逐层递增检查并使用严格比较，和相同的更晚层不会覆盖更早层。

## Python 3 实现

```python
class Solution:
    def maxLevelSum(self, root):
        best = float("-inf")
        level = 0
        q = [root]
        while q:
            level += 1
            total = 0
            nxt = []
            for p in q:
                total += p.val
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            if total > best:
                best = total
                ans = level
            q = nxt
        return ans
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

层号从一开始。初始最大和用负无穷，避免全负值时误选空层。w 为最大层宽。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
