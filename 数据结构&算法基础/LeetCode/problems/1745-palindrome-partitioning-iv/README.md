# 1745. 分割回文串 IV

[力扣中国站原题](https://leetcode.cn/problems/palindrome-partitioning-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断一个字符串能否分成三个非空回文串。

## 用位集同时更新所有回文终点

从右向左处理起点，位集记录能构成回文的所有终点。原终点右移一个下标后，与新起点字符相同的位置才可延伸。另存回文后缀的起点和可分成两段回文的起点。

## 为什么成立

长度一和二直接用字符相等判断，更长的回文由去掉两端后的回文延伸。若一个终点的下一位能开始回文后缀，则当前起点可分两段。在起点零再用同样的衔接条件检查两段标记，正好组成三段。

## Python 3 实现

```python
class Solution:
    def checkPartitioning(self, s):
        masks = {}
        for i, c in enumerate(s):
            masks[c] = masks.get(c, 0) | (1 << i)
        last = 1 << (len(s) - 1)
        ends = suffix = middle = 0
        for i in range(len(s) - 1, -1, -1):
            ends = ((ends << 1) | (3 << i)) & masks[s[i]]
            if i == 0:
                return bool(ends & (middle >> 1))
            if ends & (suffix >> 1):
                middle |= 1 << i
            if ends & last:
                suffix |= 1 << i
```

时间为 O(n⌈n/w⌉)，w 为位集每块的位数，辅助空间为 O(Σ⌈n/w⌉) 个机器字，Σ 为字母表大小。

## 边界与验证

位集下标从零起。先检查已有后缀再添加当前后缀，且相邻两段必须首尾相接，三段均非空。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
