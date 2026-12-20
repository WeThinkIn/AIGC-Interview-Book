# 2145. 统计隐藏数组数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-hidden-sequences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

已知相邻差值和每个元素允许的闭区间，求有多少个不同的原数组。

## 用前缀和跨度确定首项可选范围

先假设首项为零，扫描所有差值前缀和并跟踪最小值与最大值。可平移的位置数等于允许区间的整数数目减去前缀和跨度。

## 为什么成立

差分固定后，所有可行数组仅相差一个整体平移量。最小值和最大值都进入允许范围时，其他元素必在范围内，每个合规平移对应唯一数组。

## Python 3 实现

```python
class Solution:
    def numberOfArrays(self, differences, lower, upper):
        cur = low = high = 0
        for d in differences:
            cur += d
            if cur < low:
                low = cur
            if cur > high:
                high = cur
        return max(0, upper - lower + 1 - high + low)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首项的偏移零也属于极值候选。跨度大于允许宽度时答案为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
