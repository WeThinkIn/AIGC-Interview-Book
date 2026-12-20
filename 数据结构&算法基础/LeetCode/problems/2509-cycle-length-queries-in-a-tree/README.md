# 2509. 查询树中环的长度

[力扣中国站原题](https://leetcode.cn/problems/cycle-length-queries-in-a-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在按堆方式编号的完全二叉树中，为每对查询节点连一条新边，求它产生的环长。

## 用二进制公共前缀计算树上距离

节点编号的二进制去掉最高位后，就是从根向左或向右的路径。先把较深的节点右移到同层，异或的有效位数给出两者从公共祖先往下各走的步数。

## 为什么成立

右移一位恰好回到父节点。对齐后，最高的不同位标出两条路径第一次分叉的位置，异或位数的两倍加上原始深度差就是树上距离。新边再贡献一条边。

## Python 3 实现

```python
class Solution:
    def cycleLengthQueries(self, n, queries):
        out = []
        for x, y in queries:
            if x < y:
                x, y = y, x
            delta = x.bit_length() - y.bit_length()
            x >>= delta
            out.append(delta + 2 * (x ^ y).bit_length() + 1)
        return out
```

时间为 O(q)，按题面三十位以内的编号计算，辅助空间为 O(1)，不计输出。

## 边界与验证

若较浅点正是另一点祖先，对齐后异或为零。无需显式构造可能有十亿个节点的树。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 数组 · 二叉树 · 最近公共祖先

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
