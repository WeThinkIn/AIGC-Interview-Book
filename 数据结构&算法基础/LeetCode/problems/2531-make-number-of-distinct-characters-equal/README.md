# 2531. 使字符串中不同字符的数目相等

[力扣中国站原题](https://leetcode.cn/problems/make-number-of-distinct-characters-equal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

必须从两个字符串中各选一个字符互换，判断能否使两串的不同字符种数相同。

## 枚举交换的字母并增量计算种类变化

先统计两边频数，枚举实际存在的字符对。若不同，送出最后一个副本会使种类减一，收到未出现过的字母会使种类加一，直接比较变化后的种类数。

## 为什么成立

同一字符的不同位置互换效果完全相同，只枚举种类就能覆盖全部交换。两个不同字母的移出和移入各自影响是否存在，按条件加减即可精确求出新种类数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isItPossible(self, word1, word2):
        a, b = Counter(word1), Counter(word2)
        if abs(len(a) - len(b)) > 2:
            return False
        for x, cx in a.items():
            for y, cy in b.items():
                if x == y:
                    if len(a) == len(b):
                        return True
                elif len(a) - (cx == 1) + (y not in a) == len(b) - (cy == 1) + (
                    x not in b
                ):
                    return True
        return False
```

时间为 O(n + m + Σ²)，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

交换相同字母时两侧都不变，需单独判断。两边各至多改变一种，初始差大于二一定无解。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
