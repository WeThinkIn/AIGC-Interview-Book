# 670. 最大交换

[力扣中国站原题](https://leetcode.cn/problems/maximum-swap/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-swap/submissions/764152195/)已核对 113/113 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 84.66%。 [查看同语言对比](../../官方判题.md)

至多交换一次十进制数位，让整数尽量大。

## 从右向左记最值得交换的一对位置

从低位向高位扫描，始终保存后方最大数字最靠右的位置。若当前位可以增大，就覆盖之前的候选。

## 为什么成立

十进制数的高位更重要，最后一次记录对应最左的可提升位置。能换来的数字相同时，把被换下的小数字放到最右端才对结果影响最小。

## Python 3 实现

```python
class Solution:
    def maximumSwap(self, num):
        s = list(str(num))
        right = len(s) - 1
        a = b = -1
        for i in range(right - 1, -1, -1):
            if s[i] > s[right]:
                right = i
            elif s[i] < s[right]:
                a, b = i, right
        if a >= 0:
            s[a], s[b] = s[b], s[a]
        return int("".join(s))
```

时间为 O(d)，d 为位数，辅助空间为 O(d)。

## 边界与验证

最大数位重复时不要更新到更靠左的位置。没有提升机会时保留原数。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
