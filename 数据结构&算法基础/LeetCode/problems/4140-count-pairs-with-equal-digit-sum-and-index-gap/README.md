# 4140. 统计数位和相等且满足下标间距的数对

[力扣中国站原题](https://leetcode.cn/problems/count-pairs-with-equal-digit-sum-and-index-gap/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

计数下标差至少为 d 且对应数位和相同的数对。

## 到达最小间距时再登记左端点

把各项数位和紧凑地存进 bytearray。右端点 j 从 d 开始扫描，先把 j−d 的数位和计入频次数组，再取出与当前数位和相同的频次。

## 为什么成立

查询时频次恰好覆盖 0 到 j−d 的全部位置，因此每个合法数对只在右端点出现时计算一次。题设上界为 10⁹，最大数位和为 81。

## Python 3 实现

```python
class Solution:
    def countPairs(self, nums: list[int], d: int) -> int:
        def digit_sum(x):
            total = 0
            while x:
                x, digit = divmod(x, 10)
                total += digit
            return total

        if d >= len(nums):
            return 0
        eligible = [0] * 82
        sums = bytearray(map(digit_sum, nums))
        result = 0
        for j in range(d, len(nums)):
            eligible[sums[j - d]] += 1
            result += eligible[sums[j]]
        return result
```

时间为 O(n log₁₀ M)，M 为最大值加一，辅助空间为 O(n)。

## 边界与验证

先查询再登记会漏掉间距恰好为 d 的数对。10 万个相同元素且 d 为 1 时，结果超过有符号 32 位整数上限。

本地通过 3 组公开输入和 282 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
