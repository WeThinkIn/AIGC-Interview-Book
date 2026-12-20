# 1432. 改变一个整数能得到的最大差值

[力扣中国站原题](https://leetcode.cn/problems/max-difference-you-can-get-from-changing-an-integer/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

分别对同一整数做一次全局数位替换，要求无前导零，求两结果的最大差。

## 分别优化最靠左的可变数位

最大值将第一个非九数字全部换成九。最小值优先将首位换为一，若首位已经是一，则把首个不同于零和一的数字全换成零。

## 为什么成立

等长正整数按首个不同位决定大小。最早能改善的数位应取允许的极值，同一替换作用于其后各位也不会改变该位的优先性。

## Python 3 实现

```python
class Solution:
    def maxDiff(self, num):
        s = str(num)
        hi = s
        for c in s:
            if c != "9":
                hi = s.replace(c, "9")
                break
        lo = s
        if s[0] != "1":
            lo = s.replace(s[0], "1")
        else:
            for c in s[1:]:
                if c not in "01":
                    lo = s.replace(c, "0")
                    break
        return int(hi) - int(lo)
```

时间为 O(L)，L 为十进制位数，辅助空间为 O(L)。

## 边界与验证

首位已经为一时不能把后面的所有一换成零，否则首位也会被替换。允许数字保持不变。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
