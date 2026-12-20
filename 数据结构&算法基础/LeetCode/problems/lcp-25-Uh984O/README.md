# LCP 25. 古董键盘

[力扣中国站原题](https://leetcode.cn/problems/Uh984O/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

二十六种字母中每种最多出现 k 次，求可组成的长度 n 的字符串数。

## 给新字母选择最终出现的位置

逐个引入字母。若新字母在长度为 j 的串中出现 c 次，先从 j 个位置选出 c 个，其余位置按顺序填入此前字母构成的字符串。

## 为什么成立

任意完整字符串都唯一确定新字母的位置集合和删除它后的旧串，两个部分独立选择并相乘。枚举所有允许的出现次数即可。

## Python 3 实现

```python
from math import comb


class Solution:
    def keyboard(self, k, n):
        mod = 1000000007
        dp = [1] + [0] * n
        for i in range(1, 27):
            for size in range(min(n, i * k), 0, -1):
                dp[size] = (
                    sum(comb(size, c) * dp[size - c] for c in range(min(k, size) + 1))
                    % mod
                )
        return dp[n]
```

时间为 O(26nk)，k 至多为五，辅助空间为 O(n)。

## 边界与验证

长度维度要倒序更新，避免把新引入的字母重复使用。空字符串有一种构造方式。

本地通过 2 组公开输入和 25 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
