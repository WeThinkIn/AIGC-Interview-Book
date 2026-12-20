# 1043. 分隔数组以得到最大和

[力扣中国站原题](https://leetcode.cn/problems/partition-array-for-maximum-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把数组分成长度不超过 k 的若干段，每段元素统一改为本段最大值，求最大的数组和。

## 倒序扩展最后一段并更新最大值

记前 i 项能取得的最佳总和。依次枚举最后一段的起点 j，每往左扩展一格就维护该段最大值，累加前 j 项的最优结果。

## 为什么成立

每个最优分段必有唯一的最后一段，之前部分也必须最优，否则替换前缀即可改善结果。所有合法段长都在枚举范围内。

## Python 3 实现

```python
class Solution:
    def maxSumAfterPartitioning(self, arr, k):
        n = len(arr)
        d = [0] * (n + 1)
        for i in range(1, n + 1):
            value = 0
            best = 0
            for j in range(i - 1, max(-1, i - k - 1), -1):
                if arr[j] > value:
                    value = arr[j]
                score = d[j] + (i - j) * value
                if score > best:
                    best = score
            d[i] = best
        return d[n]
```

时间为 O(nk)，辅助空间为 O(n)。

## 边界与验证

空前缀得分为零。题目数据非负，可直接从零维护段最大值。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
