# 3966. 统计范围内的好整数

[力扣中国站原题](https://leetcode.cn/problems/count-good-integers-in-a-range/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

统计闭区间内相邻十进制数位的绝对差都不超过 k 的整数数量。

## 数位动态规划记住前一个有效数字

分别计算不超过右端点和比左端点小一的合法数量。从最高位到最低位枚举数字，状态包含位置、前一有效位和是否贴着上界。

## 为什么成立

上界约束只依赖是否仍与前缀相等，数字差约束只依赖前一位。相同状态的合法后缀数量相同，可以缓存并相加。两个前缀计数之差恰好覆盖指定区间。

## Python 3 实现

```python
from functools import cache


class Solution:
    def goodIntegers(self, l, r, k):
        def count(limit):
            digits = list(map(int, str(limit)))

            @cache
            def solve(i, prev, tight):
                if i == len(digits):
                    return 1
                top = digits[i] if tight else 9
                total = 0
                for d in range(top + 1):
                    if prev != -1 and abs(prev - d) > k:
                        continue
                    last = -1 if prev == -1 and d == 0 else d
                    total += solve(i + 1, last, tight and d == top)
                return total

            return solve(0, -1, True)

        return count(r) - count(l - 1)
```

时间为 O(100d)，辅助空间为 O(10d)。

## 边界与验证

前导零不参与相邻差比较，数字内部的零要正常处理。d 为上界的十进制位数。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
