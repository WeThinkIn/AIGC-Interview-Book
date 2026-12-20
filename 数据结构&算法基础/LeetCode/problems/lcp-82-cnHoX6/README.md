# LCP 82. 万灵之树

[力扣中国站原题](https://leetcode.cn/problems/cnHoX6/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

用所有带编号的宝石作叶子构造有序满二叉树，按规定把遍历记录拼成整数，统计余数等于目标的树数。

## 对小子树统计余数，对大子树反推目标余数

用掩码区分宝石编号。一个子集的编码长度只取决于叶子的数字总长度和节点数。至多五个叶子的子树按余数计数。更大子树枚举左右划分，只遍历较小一侧的余数，利用十的模逆元反推出另一侧必须满足的余数。

## 为什么成立

固定左右子集后，拼接值等于开头的 1 加上移位后的左子树、右子树及末尾的 9，这些移位量都固定。模数与 10 互质时另一侧余数唯一。每棵树的根划分与两棵子树都唯一，因此无重无漏。A 为小表合并时遍历的余数对数，B 为反推时遍历的余数数量，S 为小表的记录总数。

## Python 3 实现

```python
from collections import Counter
from functools import cache
from math import factorial, comb


class Solution:
    def treeOfInfiniteSouls(self, gem, p, target):
        n = len(gem)
        if p in (1, 2, 5):
            return factorial(n) * comb(2 * n - 2, n - 1) // n if 9 % p == target else 0
        total = (1 << n) - 1
        width = [0] * (total + 1)
        for mask in range(1, total + 1):
            bit = mask & -mask
            width[mask] = width[mask - bit] + len(str(gem[bit.bit_length() - 1])) + 4
        power = [pow(10, i, p) for i in range(width[total] + 1)]
        undo = [pow(10, -i, p) for i in range(width[total] + 1)]

        def parts(mask):
            left = (mask - 1) & mask
            while left:
                yield left, mask ^ left
                left = (left - 1) & mask

        @cache
        def table(mask):
            if mask.bit_count() == 1:
                v = gem[mask.bit_length() - 1]
                return {(power[width[mask] - 3] + 10 * v + 9) % p: 1}
            base = power[width[mask] - 3] + 9
            counts = Counter()
            for left, right in parts(mask):
                shift = power[width[right] - 1]
                right_values = table(right).items()
                for a, first in table(left).items():
                    head = (base + shift * a) % p
                    for b, second in right_values:
                        counts[(head + 10 * b) % p] += first * second
            return counts

        def count(mask, need):
            if mask.bit_count() <= 5:
                return table(mask).get(need, 0)
            remaining = need - power[width[mask] - 3] - 9
            result = 0
            for left, right in parts(mask):
                pos = width[right] - 1
                if left.bit_count() >= right.bit_count():
                    for b, freq in table(right).items():
                        value = (remaining - 10 * b) * undo[pos] % p
                        result += freq * count(left, value)
                else:
                    for a, freq in table(left).items():
                        value = (remaining - power[pos] * a) * undo[1] % p
                        result += freq * count(right, value)
            return result

        return count(total, target)
```

时间为 O(A+B) 次模运算，辅助空间为 O(S+n·2ⁿ) 上界。

## 边界与验证

模数为 2 或 5 时只由末位 9 决定，匹配时答案为卡特兰数乘 n!。数值相同但下标不同的宝石仍需分别计数。

本地通过 2 组公开输入和 114 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
