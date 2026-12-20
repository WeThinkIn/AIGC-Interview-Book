# 1849. 将字符串拆分为递减的连续值

[力扣中国站原题](https://leetcode.cn/problems/splitting-a-string-into-descending-consecutive-values/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断数字串能否拆成至少两个数，相邻值依次减少一，允许前导零。

## 枚举首段，依次匹配减一后的数

枚举非空首段后，下一段的数值已经确定。逐位读入直到达到或超过目标，超出即放弃。目标降到零时，剩余必须全是零。

## 为什么成立

对正目标，忽略前导零后数值一旦达到目标，再添加任何数字都会变大，因此可行切点唯一。零不能再接更小的非负整数，只能作为最后一段。

## Python 3 实现

```python
class Solution:
    def splitString(self, s):
        n = len(s)
        for cut in range(1, n):
            start = int(s[:cut])
            if not start:
                continue
            i = cut
            while i < n and start > 0:
                target = start - 1
                x = 0
                while i < n and (x < target or target == 0):
                    x = x * 10 + int(s[i])
                    i += 1
                    if x >= target:
                        break
                if x != target:
                    break
                if not target:
                    if not s[i:].strip("0"):
                        return True
                    break
                if i == n:
                    return True
                start = target
        return False
```

时间为 O(n²) 次数位操作，辅助空间为 O(n)。

## 边界与验证

第一段不能耗尽原串。全为零无法严格递减，末段的多个零可一起表示零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
