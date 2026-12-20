# 2376. 统计特殊整数

[力扣中国站原题](https://leetcode.cn/problems/count-special-integers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

统计从一到指定上界的正整数中，每个数位都不同的数有多少。

## 按首个比上界小的数位分类计数

先按位数统计全部较短数字。对同长度数字，沿上界逐位固定前缀，用掩码数出当前还能选多少个更小的数字，后面的不同数位用排列数计数。

## 为什么成立

所有小于上界的同长数都有唯一的第一个不同位。固定该位后，剩余数位只需不重复，正好可以自由排列。上界一旦出现重复位，继续相同前缀已不可能合法。

## Python 3 实现

```python
from math import perm


class Solution:
    def countSpecialNumbers(self, n):
        digits = list(map(int, str(n)))
        m = len(digits)
        ans = sum(9 * perm(9, k - 1) for k in range(1, m))
        used = 0
        for i, x in enumerate(digits):
            lower = (1 << x) - 1
            choices = x - (used & lower).bit_count() - (i == 0)
            ans += choices * perm(9 - i, m - i - 1)
            if used >> x & 1:
                return ans
            used |= 1 << x
        return ans + 1
```

时间为 O(d²) 保守上界，d 为十进制位数，辅助空间为 O(d)。

## 边界与验证

首位排除零。若上界本身全部数位不同，扫描结束后还要再加一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
