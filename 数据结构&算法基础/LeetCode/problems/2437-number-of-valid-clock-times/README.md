# 2437. 有效时间的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-valid-clock-times/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

将时间串中的问号替换成数字，统计能得到多少个合法的二十四小时制时间。

## 分别枚举合法小时与分钟再相乘

对小时检查零到二十三，对分钟检查零到五十九。十位和个位分别核对已给数字，问号一律允许。把两部分匹配数相乘。

## 为什么成立

每个合法时刻唯一对应一对小时与分钟。两部分的数字限制相互独立，所以每个合格小时都可以搭配每个合格分钟。

## Python 3 实现

```python
class Solution:
    def countTime(self, time):
        def options(pattern, n):
            return sum(
                (pattern[0] == "?" or pattern[0] == str(x // 10))
                and (pattern[1] == "?" or pattern[1] == str(x % 10))
                for x in range(n)
            )

        return options(time[:2], 24) * options(time[3:], 60)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

要把个位数看成前补零的两位形式。所有位置未知时共有一千四百四十种时刻。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
