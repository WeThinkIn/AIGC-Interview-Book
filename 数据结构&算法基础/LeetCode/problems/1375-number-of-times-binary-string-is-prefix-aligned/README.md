# 1375. 二进制字符串前缀一致的次数

[力扣中国站原题](https://leetcode.cn/problems/number-of-times-binary-string-is-prefix-aligned/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

逐个将不同位置由零变为一，统计所有一恰好构成前缀的时刻数。

## 追踪已点亮位置的最右端

每步更新目前出现过的最大位置，若它等于已经执行的操作数就计数。

## 为什么成立

前 t 步点亮了 t 个不同的正整数位置。若最大位置也是 t，这些位置只能恰好是 1 到 t，反过来也成立。

## Python 3 实现

```python
class Solution:
    def numTimesAllBlue(self, flips):
        right = ans = 0
        for count, x in enumerate(flips, 1):
            right = max(right, x)
            ans += count == right
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

位置编号从一开始。最后一步一定满足条件。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
