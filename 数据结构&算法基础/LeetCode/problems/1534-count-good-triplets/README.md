# 1534. 统计好三元组

[力扣中国站原题](https://leetcode.cn/problems/count-good-triplets/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计下标递增且三组两两差值都不超过各自上限的三元组。

## 固定后两项并查询可用前缀值域

固定中间值和末值，先检查两者的差。由其余两项条件得到首值的两个闭区间，求交后用前缀频数查询此前有多少候选。

## 为什么成立

满足两个绝对差限制等价于落入两个允许区间的交集。扫描完当前中间位置才更新频次，因此查到的下标都严格小于中间位置。

## Python 3 实现

```python
class Solution:
    def countGoodTriplets(self, arr, a, b, c):
        freq = [0] * 1001
        ans = 0
        for j, y in enumerate(arr):
            for k in range(j + 1, len(arr)):
                z = arr[k]
                if abs(y - z) > b:
                    continue
                l = max(0, y - a, z - c)
                r = min(1000, y + a, z + c)
                if l <= r:
                    ans += freq[r] - (freq[l - 1] if l else 0)
            for x in range(y, 1001):
                freq[x] += 1
        return ans
```

时间为 O(n²+nU)，U=1001，辅助空间为 O(U)。

## 边界与验证

区间端点需要裁到输入值域。交集为空时不应计算负数贡献。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
