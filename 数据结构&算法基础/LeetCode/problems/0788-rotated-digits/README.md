# 788. 旋转数字

[力扣中国站原题](https://leetcode.cn/problems/rotated-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计一到 n 中每一位都可以旋转且旋转后数值改变的整数。

## 按是否已改变数字做数位动态规划

逐位只枚举可以旋转的数字。状态记录是否仍与 n 的前缀相同，以及是否已经选过旋转后会变化的数字。

## 为什么成立

零、一、八旋转后不变，二、五、六、九会变化，其他数位无法使用。走完全部数位后至少有一位变化就能得到不同的数，且每个整数对应唯一补零表示。

## Python 3 实现

```python
from functools import cache


class Solution:
    def rotatedDigits(self, n):
        digits = list(map(int, str(n)))

        @cache
        def count(i, limited, changed):
            if i == len(digits):
                return int(changed)
            top = digits[i] if limited else 9
            return sum(
                count(i + 1, limited and d == top, changed or d in (2, 5, 6, 9))
                for d in (0, 1, 2, 5, 6, 8, 9)
                if d <= top
            )

        return count(0, True, False)
```

时间为 O(log n)，辅助空间为 O(log n)。

## 边界与验证

前导零没有改变标志的作用，全零自然被排除。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
