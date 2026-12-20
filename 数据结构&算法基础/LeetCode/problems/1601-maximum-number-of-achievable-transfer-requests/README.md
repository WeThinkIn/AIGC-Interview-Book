# 1601. 最多可达成的换楼请求数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-achievable-transfer-requests/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

选出尽量多的换楼请求，使每栋楼迁入迁出人数相等。

## 折半枚举并匹配楼栋净流量

同楼请求全部保留。将各楼的净流量按三十二进制权重合成一个整数，分两半枚举子集，对同一流量保留最大人数，再匹配一正一负的结果。

## 为什么成立

每栋楼净变化的绝对值至多十六。若加权和为零，最低位变化必须是三十二的倍数，因此只能为零。逐位除去可知每楼都平衡。两半选取相互独立，匹配相反权重即可。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def maximumRequests(self, n, requests):
        fixed = sum(a == b for a, b in requests)
        move = [(1 << (5 * a)) - (1 << (5 * b)) for a, b in requests if a != b]

        def half(data):
            best = {0: 0}
            for k in range(1, len(data) + 1):
                for group in combinations(data, k):
                    best[sum(group)] = k
            return best

        m = len(move) // 2
        a, b = half(move[:m]), half(move[m:])
        return fixed + max(x + b[-v] for v, x in a.items() if -v in b)
```

时间为 O(r·2^(r/2))，r 为请求数，楼栋数按题设固定，辅助空间为 O(2^(r/2))。

## 边界与验证

空子集始终合法。按选择数量递增枚举，后写入的相同权重对应人数不会更小。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
