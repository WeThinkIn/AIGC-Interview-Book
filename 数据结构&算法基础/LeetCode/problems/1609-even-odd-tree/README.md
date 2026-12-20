# 1609. 奇偶树

[力扣中国站原题](https://leetcode.cn/problems/even-odd-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

检查二叉树偶数层是否为严格递增的奇数序列，奇数层是否为严格递减的偶数序列。

## 按层交替检查奇偶性和严格顺序

逐层从左到右读取节点，每层设置首项前的极值，验证奇偶和与上一项的大小关系，再切换下一层要求。

## 为什么成立

先加入左孩子再加入右孩子可使下一层保持从左到右的次序。严格比较每对相邻值等价于整层严格有序。

## Python 3 实现

```python
class Solution:
    def isEvenOddTree(self, root):
        layer = [root]
        odd = 1
        while layer:
            nxt = []
            prev = 0 if odd else float("inf")
            for p in layer:
                v = p.val
                if v % 2 != odd or (v <= prev if odd else v >= prev):
                    return False
                prev = v
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            odd ^= 1
            layer = nxt
        return True
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

根所在层为零。即使同层只有一个节点，也要验证奇偶性。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
