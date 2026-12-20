# 1005. K 次取反后最大化的数组和

[力扣中国站原题](https://leetcode.cn/problems/maximize-sum-of-array-after-k-negations/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每次选择一个数组元素取相反数，恰好操作 k 次后求最大数组和。

## 按负数的绝对值从大到小取反

利用数值只在负一百到一百之间的条件计频，逐组取反最小的负数。负数处理完毕后，剩余次数只需看奇偶。

## 为什么成立

取反负数 x 使和增加 2|x|，绝对值越大收益越高。同一位置取反两次不改变结果，剩余奇数次时取绝对值最小者可使损失最少。

## Python 3 实现

```python
class Solution:
    def largestSumAfterKNegations(self, nums, k):
        freq = [0] * 201
        total = 0
        low = 100
        for x in nums:
            freq[x + 100] += 1
            total += x
            if abs(x) < low:
                low = abs(x)
        for v in range(100, 0, -1):
            count = min(k, freq[100 - v])
            total += 2 * v * count
            k -= count
            if not k:
                break
        return total - 2 * low * (k % 2)
```

时间为 O(n+U)，辅助空间为 O(U)，U 为给定值域大小。

## 边界与验证

有零时可用它消化任意剩余次数。初始数组只有一个元素时同样适用。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
