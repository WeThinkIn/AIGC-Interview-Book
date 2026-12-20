# 1307. 口算难题

[力扣中国站原题](https://leetcode.cn/problems/verbal-arithmetic-puzzle/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

为不同字母分配不同十进制数字，使若干单词表示的数之和等于结果且没有前导零。

## 按竖式逐列分配数字

从个位起合并同列重复字母的系数。只枚举未赋值的加数字母，按该列总和的个位确定结果字母，再带着进位向左递归。

## 为什么成立

任何合法赋值在每一列都必须满足同一个余数和进位。枚举覆盖所有允许的加数取值，按余数确定结果不会漏解。处理完最高位后还需确认进位为零。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isSolvable(self, words, result):
        if max(map(len, words)) > len(result):
            return False
        leading = {w[0] for w in words + [result] if len(w) > 1}
        columns = []
        for i, out in enumerate(reversed(result), 1):
            count = Counter(w[-i] for w in words if len(w) >= i)
            columns.append((count.most_common(), out))
        values = {}

        def solve(i, j, total, used):
            if i == len(columns):
                return total == 0
            items, out = columns[i]
            if j == len(items):
                carry, d = divmod(total, 10)
                if out in values:
                    return values[out] == d and solve(i + 1, 0, carry, used)
                if used >> d & 1 or (not d and out in leading):
                    return False
                values[out] = d
                if solve(i + 1, 0, carry, used | 1 << d):
                    return True
                del values[out]
                return False
            c, f = items[j]
            if c in values:
                return solve(i, j + 1, total + f * values[c], used)
            free = (1023 ^ used) & ~int(c in leading)
            while free:
                bit = free & -free
                free -= bit
                d = bit.bit_length() - 1
                values[c] = d
                if solve(i, j + 1, total + f * d, used | bit):
                    return True
            values.pop(c, None)
            return False

        return solve(0, 0, 0, 0)
```

时间为 O(L·10!/(10−k)!)，k 为字母数，L 为字符总数，辅助空间为 O(L+k)。

## 边界与验证

多字符单词的首字母不能取零。一个字母也可能在同一列既作加数又作结果，这时只需核对已有值。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
