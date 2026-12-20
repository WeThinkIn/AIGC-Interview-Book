# 1343. 大小为 K 且平均值大于等于阈值的子数组数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-sub-arrays-of-size-k-and-average-greater-than-or-equal-to-threshold/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

统计长度为 k 且平均值不低于给定阈值的连续子数组。

## 定长窗口只比较整数和

先求首个窗口的和，之后每次加入右侧新元素并扣除左侧移出的元素。比较窗口和与 k 倍阈值。

## 为什么成立

窗口长度固定且为正，平均值条件等价于整数和条件。相邻窗口只差两个端点，因此一次更新就得到下一个精确和。

## Python 3 实现

```python
class Solution:
    def numOfSubarrays(self, arr, k, threshold):
        limit = k * threshold
        s = sum(arr[i] for i in range(k))
        ans = int(s >= limit)
        for i in range(k, len(arr)):
            s += arr[i] - arr[i - k]
            ans += s >= limit
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首个窗口也要参与统计。平均值恰好等于阈值时计入。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
