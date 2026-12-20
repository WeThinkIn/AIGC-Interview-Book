# 1711. 大餐计数

[力扣中国站原题](https://leetcode.cn/problems/count-good-meals/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

统计两个不同下标的美味度之和为二的非负整数次幂的方案数。

## 按较小美味度枚举可达的二次幂和

按值统计频次。若两个值相同，只有正二次幂本身能贡献组合数。其余对固定较小的值 x，从严格大于 2x 的第一个二次幂开始查补数。

## 为什么成立

不同值的每一对有唯一的较小项，目标和严格大于其两倍。逐个目标和搜索补数并相乘出现次数，能恰好计入每个下标对一次。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countPairs(self, deliciousness):
        counts = Counter(deliciousness)
        ans = 0
        for x, f in counts.items():
            if x and x & (x - 1) == 0:
                ans += f * (f - 1) // 2
            p = 1 << ((2 * x).bit_length())
            while p <= 1 << 21:
                ans += f * counts.get(p - x, 0)
                p <<= 1
        return ans % 1000000007
```

时间为 O(n+uB) 期望，B=22，辅助空间为 O(u)，u 为不同数值数。

## 边界与验证

零可以与二次幂组合，两个零不行。两数上限之和为 2²¹。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
