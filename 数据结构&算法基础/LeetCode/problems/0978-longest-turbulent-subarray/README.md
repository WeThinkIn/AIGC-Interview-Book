# 978. 最长湍流子数组

[力扣中国站原题](https://leetcode.cn/problems/longest-turbulent-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求相邻元素严格大小关系交替变化的最长连续子数组长度。

## 记录相邻比较的符号是否交替

比较当前元素和前一个元素，保存上次比较的符号与当前合法后缀长度。符号相反时延长，同向时仅保留最后一对。

## 为什么成立

连续合法区间要求每个非零比较与之前相反。若同向则无法跨过前一个比较，若相等则连最后一对都不能保留。

## Python 3 实现

```python
class Solution:
    def maxTurbulenceSize(self, arr):
        length = best = 1
        last = 0
        for i in range(1, len(arr)):
            cur = (arr[i] > arr[i - 1]) - (arr[i] < arr[i - 1])
            if not cur:
                length = 1
            elif cur == -last:
                length += 1
            else:
                length = 2
            if length > best:
                best = length
            last = cur
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只有一个元素时长度为一。相等后下一次非零比较应从二开始。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
