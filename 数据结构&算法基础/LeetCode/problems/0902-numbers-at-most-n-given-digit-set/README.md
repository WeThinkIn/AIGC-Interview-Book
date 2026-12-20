# 902. 最大为 N 的数字组合

[力扣中国站原题](https://leetcode.cn/problems/numbers-at-most-n-given-digit-set/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

用给定非零数字任意重复组成正整数，统计不超过 n 的不同数。

## 按第一个较小数位计数

先算所有小于 d 位的数。处理同位数时，沿 n 的前缀逐位查找小于当前位的数字个数，其余位均可自由选择。

## 为什么成立

同位且小于 n 的每个数都有唯一的首个较小位置。若当前位不可选，后面就不再有前缀完全相同的数。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def atMostNGivenDigitSet(self, digits, n):
        s = str(n)
        k = len(digits)
        count = sum(k**i for i in range(1, len(s)))
        for i, c in enumerate(s):
            j = bisect_left(digits, c)
            count += j * k ** (len(s) - 1 - i)
            if j == k or digits[j] != c:
                return count
        return count + 1
```

时间为 O(d log(k+1)) 次查找和 O(d) 次求幂，辅助空间为 O(d)。

## 边界与验证

k 是可用数字数，d 是 n 的位数。数字集中没有零，完整匹配时还要计入 n 本身。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
