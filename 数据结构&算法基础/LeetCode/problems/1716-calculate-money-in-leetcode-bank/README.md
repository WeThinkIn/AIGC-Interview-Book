# 1716. 计算力扣银行的钱

[力扣中国站原题](https://leetcode.cn/problems/calculate-money-in-leetcode-bank/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从每天存入递增金额并且每周起始金额加一的规则，计算前 n 天累计存款。

## 分别求完整周和最后不足一周的等差和

第一周总额为二十八，之后每个完整周比前一周多七。把天数整除七后，剩余天数从已过周数加一开始累加。

## 为什么成立

每周对应位置都比上周多一，七天合计增加七。完整周构成等差数列，最后几天的金额也按步长一递增，两段分别求和即可。

## Python 3 实现

```python
class Solution:
    def totalMoney(self, n):
        weeks, days = divmod(n, 7)
        return (
            weeks * 28
            + 7 * weeks * (weeks - 1) // 2
            + days * (2 * weeks + days + 1) // 2
        )
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

整周结束时余数为零。首周不足七天时只有尾段贡献。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
