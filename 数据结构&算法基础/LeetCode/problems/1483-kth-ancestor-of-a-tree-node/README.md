# 1483. 树节点的第 K 个祖先

[力扣中国站原题](https://leetcode.cn/problems/kth-ancestor-of-a-tree-node/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

支持多次查询树中某节点向上第 k 步的祖先。

## 预处理二次幂距离的祖先

第零层记录直接父节点，高一层通过两次低一层跳跃得到。查询时按 k 的二进制置位依次跳跃。

## 为什么成立

两次向上走相同距离等价于一次走双倍距离，故每层准确表示一种二次幂。所选距离之和恰为 k，且树中向上路径唯一。

## Python 3 实现

```python
class TreeAncestor:
    def __init__(self, n, parent):
        self.up = [parent]
        for _ in range(1, n.bit_length()):
            old = self.up[-1]
            self.up.append([old[p] if p >= 0 else -1 for p in old])

    def getKthAncestor(self, node, k):
        while k and node != -1:
            low = k & -k
            level = low.bit_length() - 1
            if level >= len(self.up):
                return -1
            node = self.up[level][node]
            k -= low
        return node
```

时间为 预处理 O(n log n)，查询 O(log k)，辅助空间为 O(n log n)。

## 边界与验证

一旦祖先不存在就停止，避免把负一当作 Python 的末尾下标。父节点编号不必小于子节点。

本地通过 1 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 树 · 深度优先搜索 · 广度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
