# 357. 统计各位数字都不同的数字个数

[力扣中国站原题](https://leetcode.cn/problems/count-numbers-with-unique-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/count-numbers-with-unique-digits/submissions/764045805/)已核对 9/9 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 19.49%。 [查看同语言对比](../../官方判题.md)

统计从零到十的 n 次幂之前，十进制中各位互不相同的整数数量。

## 按十进制有效位数计数

零和九个一位正整数合计十种。多位正整数首位有九种选择，之后每加一位就从尚未用过的数字里任选一个。

## 为什么成立

长度为 k 的合法正整数删去末位后是唯一的合法 k−1 位前缀。它已用掉 k−1 个数字，所以每个前缀恰有 11−k 种延长方式。

## Python 3 实现

```python
class Solution:
    def countNumbersWithUniqueDigits(self, n):
        if n == 0:
            return 1
        ans, ways = 10, 9
        for size in range(2, min(n, 10) + 1):
            ways *= 11 - size
            ans += ways
        return ans
```

时间为 O(min(n,10))，辅助空间为 O(1)。

## 边界与验证

n 为零时只有零。零不能作为多位数的首位，但可以出现在后续位置。

本地通过 2 组公开输入和 6 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
