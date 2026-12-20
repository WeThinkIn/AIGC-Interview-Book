# 1104. 二叉树寻路

[力扣中国站原题](https://leetcode.cn/problems/path-in-zigzag-labelled-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

无限二叉树逐层交替左右编号，返回从根到目标编号的完整路径。

## 先做层内镜像，再求父节点

当前层最小编号是其最高有效位对应的二次幂 lo，最大编号为 2lo−1。用两端和减去当前编号得镜像位置，再整除二。

## 为什么成立

相邻两层的编号方向总相反，先在层内反转可使当前编号与上一层同向。此时两个连续孩子对应同一个父编号，整除二正好还原。

## Python 3 实现

```python
class Solution:
    def pathInZigZagTree(self, label):
        path = []
        while label:
            path.append(label)
            lo = 1 << (label.bit_length() - 1)
            label = (3 * lo - 1 - label) // 2
        return path[::-1]
```

时间为 O(log label)，辅助空间为 O(1)，不含输出。

## 边界与验证

根编号为一，它的镜像仍为一，继续整除得到零，遍历结束后反转结果。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 数学 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
