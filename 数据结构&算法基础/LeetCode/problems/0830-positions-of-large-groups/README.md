# 830. 较大分组的位置

[力扣中国站原题](https://leetcode.cn/problems/positions-of-large-groups/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从左到右返回所有长度至少为三的最大同字符连续段。

## 连续段结束时记录闭区间

保存当前段的首下标。遇到不同字符或到达串尾时，按当前长度决定是否记录该段，再让下一个位置成为新起点。

## 为什么成立

字符变化的位置恰好是相邻最大连续段的分界点。每个段都在自己的右边界被检查一次，记录结果自然有序。

## Python 3 实现

```python
class Solution:
    def largeGroupPositions(self, s):
        ans = []
        i = 0
        for j in range(1, len(s) + 1):
            if j == len(s) or s[j] != s[i]:
                if j - i >= 3:
                    ans.append([i, j - 1])
                i = j
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

遍历下标到字符串长度为止，先判断是否到达末尾，再读取字符。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
